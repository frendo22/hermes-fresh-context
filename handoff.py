"""Deterministic short handoff builder for fresh-context resets."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from .detector import FRESH_CONTEXT_HANDOFF_PREFIX, PendingState, extract_message_text

SEARCH_HISTORY_POINTER: str = (
    "Earlier history from this chat is archived; use session_search if needed."
)
OPEN_ITEMS_SHORTENED_NOTE: str = (
    "Note: Some open items above were shortened; call open_items list for the full text."
)
HANDOFF_SHORTENED_NOTE: str = (
    "Note: Handoff was shortened. You must read full open items with open_items list and check "
    "archived chat with session_search before acting on a shortened line."
)
HANDOFF_SHORTENED_NOTE_NO_OPEN_ITEMS: str = (
    "Note: Handoff was shortened. You must check archived chat with session_search before acting "
    "on a shortened line."
)

_DRAFT_PATH_RE: re.Pattern[str] = re.compile(
    r"(?:~|/[\w.\-]+)(?:/[\w.\-]+)*draft[\w.\-]*(?:/[\w.\-]+)*(?:\.[A-Za-z0-9]{1,10})?",
    re.IGNORECASE,
)

_DECISION_LINE_RE: re.Pattern[str] = re.compile(
    r"(?im)^\s*[-*]\s*(?:\[\s*\]|TBD|TODO|DECISION|OPEN)\s*:?\s*(.+)$"
)


@dataclass
class HandoffItems:
    """Structured open items extracted without an LLM call."""

    open_items: list[str] = field(default_factory=list)
    open_drafts: list[str] = field(default_factory=list)
    pending_decisions: list[str] = field(default_factory=list)
    running_jobs: list[str] = field(default_factory=list)
    open_items_shortened: bool = False

    def is_empty(self) -> bool:
        return (
            len(self.open_items) == 0
            and len(self.open_drafts) == 0
            and len(self.pending_decisions) == 0
            and len(self.running_jobs) == 0
        )


def _append_unique(items: list[str], value: str, *, limit: int = 5) -> None:
    cleaned: str = " ".join(value.split()).strip()
    if not cleaned:
        return
    if cleaned not in items and len(items) < limit:
        items.append(cleaned)


def _extract_open_todos(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    """Read open todo items from the latest todo tool call, if present."""
    for msg in reversed(messages):
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") != "assistant":
            continue
        tool_calls: Any = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for call in reversed(tool_calls):
            if not isinstance(call, Mapping):
                continue
            fn: Any = call.get("function")
            if not isinstance(fn, Mapping) or fn.get("name") != "todo":
                continue
            raw_args: Any = fn.get("arguments")
            parsed: Any = None
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                except ValueError:
                    parsed = None
            elif isinstance(raw_args, Mapping):
                parsed = raw_args
            if not isinstance(parsed, Mapping):
                continue
            todos: Any = parsed.get("todos")
            if not isinstance(todos, list):
                continue
            open_items: list[str] = []
            for entry in todos:
                if not isinstance(entry, Mapping):
                    continue
                status: str = str(entry.get("status") or "").strip().lower()
                if status in {"pending", "in_progress"}:
                    content: str = str(entry.get("content") or "").strip()
                    if content:
                        open_items.append(content[:120])
            return open_items
    return []


def collect_handoff_items(
    prior_messages: Sequence[Mapping[str, Any]],
    pending: PendingState,
    *,
    open_items: Optional[Sequence[str]] = None,
    open_items_shortened: bool = False,
) -> HandoffItems:
    """Combine recorded open items with pattern-detected drafts, decisions, and running jobs."""
    items: HandoffItems = HandoffItems()

    if open_items:
        for entry in open_items:
            cleaned: str = " ".join(str(entry).split()).strip()
            if cleaned and cleaned not in items.open_items:
                items.open_items.append(cleaned)
    items.open_items_shortened = bool(open_items_shortened and items.open_items)

    for draft in pending.open_drafts:
        _append_unique(items.open_drafts, draft)

    for decision in pending.pending_decisions:
        _append_unique(items.pending_decisions, decision)

    for job in pending.running_jobs:
        job_id: str = job.get("id", "unknown")
        cmd: str = job.get("command", "")
        if cmd:
            _append_unique(items.running_jobs, f"{job_id} ({cmd})")
        else:
            _append_unique(items.running_jobs, job_id)

    for job in pending.stale_jobs:
        job_id = job.get("id", "unknown")
        cmd = job.get("command", "")
        if cmd:
            _append_unique(items.running_jobs, f"{job_id} ({cmd})")
        else:
            _append_unique(items.running_jobs, job_id)

    # Scan only the last few messages for explicit draft file paths or unchecked items.
    recent: Sequence[Mapping[str, Any]] = prior_messages[-8:]
    for msg in recent:
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") not in {"assistant", "tool"}:
            continue
        text: str = extract_message_text(msg.get("content"))
        if not text:
            continue
        for path in _DRAFT_PATH_RE.findall(text):
            _append_unique(items.open_drafts, path)
        if msg.get("role") == "assistant":
            for match in _DECISION_LINE_RE.findall(text):
                _append_unique(items.pending_decisions, match[:120])

    for todo_item in _extract_open_todos(prior_messages):
        _append_unique(items.pending_decisions, todo_item)

    return items


def build_handoff_text(
    items: HandoffItems,
    *,
    max_chars: int = 1200,
    always_include_search_pointer: bool = False,
    open_items_enabled: bool = True,
) -> str:
    """Format a short handoff note, or '' when nothing is open."""
    if items.is_empty():
        if always_include_search_pointer:
            text: str = f"{FRESH_CONTEXT_HANDOFF_PREFIX} {SEARCH_HISTORY_POINTER}"
            return text[:max_chars]
        return ""

    body_lines: list[str] = [FRESH_CONTEXT_HANDOFF_PREFIX]
    if items.open_items:
        body_lines.append("Open items:")
        for entry in items.open_items:
            body_lines.append(f"- {entry}")
    if items.open_drafts:
        body_lines.append("Open drafts: " + "; ".join(items.open_drafts))
    if items.pending_decisions:
        body_lines.append("Pending decisions: " + "; ".join(items.pending_decisions))
    if items.running_jobs:
        body_lines.append("Running jobs: " + "; ".join(items.running_jobs))

    full_lines: list[str] = list(body_lines)
    if items.open_items_shortened:
        full_lines.append(OPEN_ITEMS_SHORTENED_NOTE)
    full_lines.append(SEARCH_HISTORY_POINTER)

    rendered: str = "\n".join(full_lines)
    if len(rendered) <= max_chars:
        return rendered

    # Reserve room for the whole-handoff shortened note so the note itself is not cut.
    shortened_note: str = HANDOFF_SHORTENED_NOTE
    if not open_items_enabled:
        shortened_note = HANDOFF_SHORTENED_NOTE_NO_OPEN_ITEMS
    if max_chars <= len(shortened_note):
        return shortened_note[:max_chars]

    body_text: str = "\n".join(body_lines)
    footer: str = "\n" + shortened_note
    if len(body_text) + len(footer) <= max_chars:
        return body_text + footer

    body_budget: int = max_chars - len(footer) - 3
    if body_budget >= len(FRESH_CONTEXT_HANDOFF_PREFIX):
        trimmed: str = body_text[:body_budget].rstrip()
        if trimmed.endswith("..."):
            return trimmed + footer
        return trimmed + "..." + footer
    if max_chars >= len(FRESH_CONTEXT_HANDOFF_PREFIX) + len(footer):
        return FRESH_CONTEXT_HANDOFF_PREFIX + footer
    return shortened_note


def make_handoff_message(handoff_text: str) -> Optional[dict[str, Any]]:
    """Build a Hermes-compatible compaction handoff message dict, or None when empty."""
    if not handoff_text.strip():
        return None
    return {
        "role": "user",
        "content": handoff_text,
        "_compressed_summary": True,
        "display_kind": "hidden",
    }
