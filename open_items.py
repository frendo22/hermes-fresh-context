"""Per-conversation open-items store and agent tool schema for fresh-context."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from .config import (
    DEFAULT_OPEN_ITEMS_MAX_ITEM_CHARS,
    DEFAULT_OPEN_ITEMS_MAX_STORED_CHARS,
)

logger = logging.getLogger(__name__)

OPEN_ITEMS_TOOL_NAME: str = "open_items"
DEFAULT_PLUGIN_STORAGE_NAME: str = "fresh-context"
HANDOFF_ITEM_SHORTENED_MARKER: str = "... [shortened]"


def build_open_items_tool_schema(
    max_item_chars: int = DEFAULT_OPEN_ITEMS_MAX_ITEM_CHARS,
    max_stored_chars: int = DEFAULT_OPEN_ITEMS_MAX_STORED_CHARS,
) -> dict[str, Any]:
    """Build the open_items tool schema, static for given display and storage limits."""
    return {
        "name": OPEN_ITEMS_TOOL_NAME,
        "description": (
            "Track short-lived open items for this conversation so they survive idle context resets. "
            "Call action='add' only when: "
            "(1) the user made a decision, "
            "(2) a draft is waiting for the user's approval, or "
            "(3) something was promised for later. "
            "Do NOT record lasting facts or user preferences here — those belong in memory. "
            f"The full text is kept (up to {max_stored_chars} characters); "
            f"the handoff may show a shortened form for items over {max_item_chars} characters. "
            "Call action='resolve' with the item id as soon as an item is done, approved, or no longer relevant. "
            "Call action='list' to inspect currently open items with their full text. "
            "Re-adding an existing item refreshes its expiry."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "resolve", "list"],
                    "description": "Operation to perform: add a new open item, resolve an existing item, or list open items.",
                },
                "text": {
                    "type": "string",
                    "description": (
                        f"Summary of the open item; full text is stored up to {max_stored_chars} characters "
                        f"and may be shortened past {max_item_chars} characters in the handoff "
                        "(required for action='add'; "
                        "optional exact-match fallback for action='resolve' when id is omitted)."
                    ),
                },
                "id": {
                    "type": "string",
                    "description": "Item id returned by add/list (used with action='resolve').",
                },
            },
            "required": ["action"],
        },
    }


# Keep the default schema exported and byte-stable for prompt caching.
OPEN_ITEMS_TOOL_SCHEMA: dict[str, Any] = build_open_items_tool_schema()

_LOCK_STRIPES: tuple[threading.Lock, ...] = tuple(threading.Lock() for _ in range(64))


@dataclass(frozen=True)
class OpenItem:
    """One active open item belonging to a conversation."""

    id: str
    text: str
    created_at: float
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def format_open_item_for_handoff(
    item: OpenItem,
    *,
    max_chars: Optional[int] = None,
) -> tuple[str, bool]:
    """Format one open item for the handoff, shortening display text past max_chars."""
    text: str = item.text
    if max_chars is None or len(text) <= max_chars:
        return (f"[#{item.id}] {text}", False)
    if max_chars <= 0:
        return (f"[#{item.id}]", True)
    marker_len: int = len(HANDOFF_ITEM_SHORTENED_MARKER)
    if max_chars > marker_len:
        shortened: str = text[: max_chars - marker_len].rstrip() + HANDOFF_ITEM_SHORTENED_MARKER
    elif max_chars > 3:
        shortened = text[: max_chars - 3].rstrip() + "..."
    else:
        shortened = text[:max_chars]
    return (f"[#{item.id}] {shortened}", True)


def _normalize_text(text: str) -> str:
    return " ".join(text.split()).strip()


def _truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    cleaned: str = _normalize_text(text)
    if max_chars <= 0:
        return ("", bool(cleaned))
    if len(cleaned) <= max_chars:
        return (cleaned, False)
    if max_chars <= 3:
        return (cleaned[:max_chars], True)
    truncated: str = cleaned[: max_chars - 3].rstrip() + "..."
    return (truncated, True)


def _is_expired(item: OpenItem, now: float, max_age_days: float) -> bool:
    if max_age_days <= 0.0:
        return False
    age_seconds: float = now - item.updated_at
    return age_seconds >= max_age_days * 86400.0


def _normalize_item_id(raw_id: Any) -> str:
    if raw_id is None or isinstance(raw_id, bool):
        return ""
    cleaned: str = str(raw_id).strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if cleaned.startswith("#"):
        cleaned = cleaned[1:].strip()
    return cleaned


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically using Hermes's public helper, with a stdlib fallback."""
    _ensure_private_dir(path.parent)
    try:
        from utils import atomic_json_write

        atomic_json_write(path, dict(payload), mode=0o600)
        return
    except ImportError:
        pass

    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path: Path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@contextmanager
def _locked_file(path: Path) -> Iterator[None]:
    """Serialize read-modify-write across threads and processes for one conversation file."""
    lock_path: Path = path.with_name(f".{path.name}.lock")
    lock_key: str = str(lock_path.resolve(strict=False))
    stripe_idx: int = int(hashlib.sha256(lock_key.encode("utf-8")).hexdigest()[:8], 16) % len(
        _LOCK_STRIPES
    )
    thread_lock: threading.Lock = _LOCK_STRIPES[stripe_idx]

    with thread_lock:
        _ensure_private_dir(lock_path.parent)
        with open(lock_path, "a+b") as handle:
            try:
                os.chmod(lock_path, 0o600)
            except OSError:
                pass
            locked: bool = False
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                locked = True
            except ImportError:
                pass
            try:
                yield
            finally:
                if locked:
                    try:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    except Exception:
                        pass


class OpenItemsStore:
    """Per-conversation durable JSON store under Hermes's public plugin data directory."""

    def __init__(
        self,
        *,
        plugin_name: str = DEFAULT_PLUGIN_STORAGE_NAME,
        storage_dir: Optional[Path] = None,
    ) -> None:
        self._plugin_name: str = plugin_name
        if storage_dir is not None:
            self._storage_dir: Optional[Path] = Path(storage_dir)
        else:
            self._storage_dir = None

    def _base_dir(self) -> Path:
        if self._storage_dir is not None:
            return self._storage_dir / "open_items"
        from plugins.plugin_storage import plugin_data_dir

        return plugin_data_dir(self._plugin_name) / "open_items"

    def _conversation_path(self, conversation_key: str) -> Path:
        digest: str = hashlib.sha256(conversation_key.encode("utf-8")).hexdigest()[:24]
        return self._base_dir() / f"{digest}.json"

    def _read_state_unlocked(self, path: Path) -> tuple[int, list[OpenItem]]:
        if not path.is_file():
            return (1, [])
        raw_text: str = path.read_text(encoding="utf-8-sig")
        data: Any = json.loads(raw_text)
        if not isinstance(data, Mapping):
            raise ValueError(f"Open items file {path} must contain a JSON object")
        raw_next_seq: Any = data.get("next_seq", 1)
        next_seq: int = 1
        if isinstance(raw_next_seq, int) and not isinstance(raw_next_seq, bool) and raw_next_seq >= 1:
            next_seq = raw_next_seq
        raw_items: Any = data.get("items", [])
        if not isinstance(raw_items, list):
            raise ValueError(f"Open items file {path} has non-list 'items'")
        items: list[OpenItem] = []
        max_numeric_id: int = 0
        for entry in raw_items:
            if not isinstance(entry, Mapping):
                continue
            item_id: str = _normalize_item_id(entry.get("id"))
            text: str = _normalize_text(str(entry.get("text") or ""))
            if not item_id or not text:
                continue
            created_raw: Any = entry.get("created_at")
            updated_raw: Any = entry.get("updated_at")
            if (
                not isinstance(created_raw, (int, float))
                or isinstance(created_raw, bool)
                or not math.isfinite(created_raw)
            ):
                continue
            if (
                not isinstance(updated_raw, (int, float))
                or isinstance(updated_raw, bool)
                or not math.isfinite(updated_raw)
            ):
                updated_raw = created_raw
            items.append(
                OpenItem(
                    id=item_id,
                    text=text,
                    created_at=float(created_raw),
                    updated_at=float(updated_raw),
                )
            )
            if item_id.isascii() and item_id.isdigit():
                numeric_id: int = int(item_id)
                if numeric_id > max_numeric_id:
                    max_numeric_id = numeric_id
        if next_seq <= max_numeric_id:
            next_seq = max_numeric_id + 1
        return (next_seq, items)

    def _write_state_unlocked(
        self,
        path: Path,
        conversation_key: str,
        next_seq: int,
        items: list[OpenItem],
    ) -> None:
        payload: dict[str, Any] = {
            "version": 1,
            "conversation_key": conversation_key,
            "next_seq": next_seq,
            "items": [item.to_dict() for item in items],
        }
        _atomic_write_json(path, payload)

    def list_items(
        self,
        conversation_key: str,
        *,
        now: float,
        max_age_days: float,
    ) -> list[OpenItem]:
        """Read-only list of non-expired open items for a conversation."""
        if not conversation_key:
            return []
        path: Path = self._conversation_path(conversation_key)
        if not path.is_file():
            return []
        with _locked_file(path):
            _next_seq, items = self._read_state_unlocked(path)
        return [item for item in items if not _is_expired(item, now, max_age_days)]

    def add_item(
        self,
        conversation_key: str,
        text: str,
        *,
        now: float,
        max_items: int,
        max_stored_chars: int = DEFAULT_OPEN_ITEMS_MAX_STORED_CHARS,
        max_age_days: float,
    ) -> dict[str, Any]:
        """Add or renew an open item for a conversation, enforcing caps and pruning expired items."""
        if not conversation_key:
            return {"ok": False, "action": "add", "error": "No active conversation id."}
        stored_text, was_truncated = _truncate_text(text, max_stored_chars)
        if not stored_text:
            return {"ok": False, "action": "add", "error": "Item text must not be empty."}

        path: Path = self._conversation_path(conversation_key)
        with _locked_file(path):
            next_seq, raw_items = self._read_state_unlocked(path)
            active: list[OpenItem] = [
                item for item in raw_items if not _is_expired(item, now, max_age_days)
            ]

            target_lower: str = stored_text.lower()
            for idx, existing in enumerate(active):
                if existing.text.lower() == target_lower:
                    renewed: OpenItem = OpenItem(
                        id=existing.id,
                        text=stored_text,
                        created_at=existing.created_at,
                        updated_at=float(now),
                    )
                    active[idx] = renewed
                    self._write_state_unlocked(path, conversation_key, next_seq, active)
                    return {
                        "ok": True,
                        "action": "add",
                        "renewed": True,
                        "truncated": was_truncated,
                        "item": renewed.to_dict(),
                        "count": len(active),
                    }

            if len(active) >= max_items:
                if len(active) != len(raw_items):
                    self._write_state_unlocked(path, conversation_key, next_seq, active)
                return {
                    "ok": False,
                    "action": "add",
                    "error": (
                        f"Open items limit reached ({max_items}). "
                        "Resolve an existing item before adding a new one."
                    ),
                    "max_items": max_items,
                    "count": len(active),
                }

            created: OpenItem = OpenItem(
                id=str(next_seq),
                text=stored_text,
                created_at=float(now),
                updated_at=float(now),
            )
            active.append(created)
            self._write_state_unlocked(path, conversation_key, next_seq + 1, active)
            return {
                "ok": True,
                "action": "add",
                "renewed": False,
                "truncated": was_truncated,
                "item": created.to_dict(),
                "count": len(active),
            }

    def resolve_item(
        self,
        conversation_key: str,
        *,
        item_id: str = "",
        text: str = "",
        now: float,
        max_age_days: float,
    ) -> dict[str, Any]:
        """Resolve (remove) an open item by id, or by exact normalized text when id is omitted."""
        if not conversation_key:
            return {"ok": False, "action": "resolve", "error": "No active conversation id."}

        clean_id: str = _normalize_item_id(item_id)
        clean_text: str = _normalize_text(text)
        if not clean_id and not clean_text:
            return {
                "ok": False,
                "action": "resolve",
                "error": "Provide 'id' (or exact 'text') of the item to resolve.",
            }

        path: Path = self._conversation_path(conversation_key)
        if not path.is_file():
            return {
                "ok": False,
                "action": "resolve",
                "error": f"Open item not found: {clean_id or clean_text}",
                "remaining": 0,
            }

        with _locked_file(path):
            next_seq, raw_items = self._read_state_unlocked(path)
            active: list[OpenItem] = [
                item for item in raw_items if not _is_expired(item, now, max_age_days)
            ]

            match_idx: Optional[int] = None
            if clean_id:
                for idx, item in enumerate(active):
                    if item.id == clean_id:
                        match_idx = idx
                        break
            if match_idx is None and clean_text:
                target_lower: str = clean_text.lower()
                for idx, item in enumerate(active):
                    if item.text.lower() == target_lower:
                        match_idx = idx
                        break

            if match_idx is None:
                if len(active) != len(raw_items):
                    self._write_state_unlocked(path, conversation_key, next_seq, active)
                return {
                    "ok": False,
                    "action": "resolve",
                    "error": f"Open item not found: {clean_id or clean_text}",
                    "remaining": len(active),
                    "items": [item.to_dict() for item in active],
                }

            removed: OpenItem = active.pop(match_idx)
            self._write_state_unlocked(path, conversation_key, next_seq, active)
            return {
                "ok": True,
                "action": "resolve",
                "resolved": removed.to_dict(),
                "remaining": len(active),
            }
