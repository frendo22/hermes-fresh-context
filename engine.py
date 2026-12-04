"""FreshContextEngine: time-gap fresh-context reset wrapping Hermes ContextCompressor."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from agent.context_engine import ContextEngine

from .config import FreshContextConfig, load_fresh_context_config, load_hermes_config_readonly
from .detector import (
    HermesRuntimeStateProbe,
    ResetDecision,
    RuntimeStateProbe,
    TopicContinuationJudge,
    evaluate_reset,
    extract_message_text,
)
from .handoff import (
    HandoffItems,
    build_handoff_text,
    collect_handoff_items,
    make_handoff_message,
)
from .open_items import (
    OPEN_ITEMS_TOOL_NAME,
    OpenItem,
    OpenItemsStore,
    build_open_items_tool_schema,
    format_open_item_for_handoff,
)

logger = logging.getLogger(__name__)

_DB_PERSISTED_MARKER: str = "_db_persisted"
_COMPACTION_TAIL_MARKER: str = "_compaction_tail"


def _is_compaction_summary(msg: Mapping[str, Any]) -> bool:
    try:
        from session_rules.turns import is_compaction_summary_message

        return bool(is_compaction_summary_message(msg))
    except Exception:
        return bool(msg.get("_compressed_summary"))


def _find_last_visible_assistant_reply(
    messages: list[dict[str, Any]],
    end_idx: int,
) -> tuple[Optional[int], Optional[dict[str, Any]]]:
    """Return (index, message) of the newest visible non-tool assistant reply before end_idx.

    Matches Hermes's reply-anchor selection (agent/conversation_compression_reply_anchor.py)
    so the engine carries that reply itself with its original timestamp and tail marker.
    """
    idx: int = end_idx - 1
    while idx >= 0:
        msg: Any = messages[idx]
        if isinstance(msg, Mapping) and msg.get("role") == "assistant":
            if not msg.get("tool_calls") and not _is_compaction_summary(msg):
                if extract_message_text(msg.get("content")).strip():
                    return (idx, dict(msg))
        idx -= 1
    return (None, None)


def _estimate_chars(messages: list[dict[str, Any]]) -> int:
    total: int = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        total += len(extract_message_text(msg.get("content"))) + 16
    return total


def _clean_copy_for_compaction(msg: Mapping[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = dict(msg)
    copied.pop(_DB_PERSISTED_MARKER, None)
    return copied


def _build_default_compressor(
    *,
    model: str,
    context_length: int,
    hermes_cfg: Mapping[str, Any],
) -> ContextEngine:
    from agent.context_compressor import ContextCompressor

    comp_cfg: Any = hermes_cfg.get("compression")
    if not isinstance(comp_cfg, Mapping):
        comp_cfg = {}

    threshold: float = float(comp_cfg.get("threshold", 0.50) or 0.50)
    protect_first: int = int(comp_cfg.get("protect_first_n", 3) or 3)
    protect_last: int = int(comp_cfg.get("protect_last_n", 20) or 20)
    target_ratio: float = float(comp_cfg.get("target_ratio", 0.20) or 0.20)
    min_tail_users: int = int(comp_cfg.get("min_tail_user_messages", 1) or 1)
    tail_mode: str = str(comp_cfg.get("tail_mode", "lean") or "lean")
    abort_on_failure: bool = bool(comp_cfg.get("abort_on_summary_failure", False))
    threshold_cap: Any = comp_cfg.get("threshold_tokens")
    model_thresholds: Any = comp_cfg.get("model_thresholds")
    if not isinstance(model_thresholds, dict):
        model_thresholds = {}

    effective_model: str = model
    if not effective_model:
        model_cfg: Any = hermes_cfg.get("model")
        if isinstance(model_cfg, str) and model_cfg.strip():
            effective_model = model_cfg.strip()
        elif isinstance(model_cfg, Mapping):
            effective_model = str(model_cfg.get("default") or model_cfg.get("model") or "unknown")
        else:
            effective_model = "unknown"

    cfg_ctx_len: Optional[int] = None
    if context_length > 0:
        cfg_ctx_len = context_length

    return ContextCompressor(
        model=effective_model,
        threshold_percent=threshold,
        protect_first_n=protect_first,
        protect_last_n=protect_last,
        summary_target_ratio=target_ratio,
        quiet_mode=True,
        config_context_length=cfg_ctx_len,
        abort_on_summary_failure=abort_on_failure,
        model_thresholds=model_thresholds,
        threshold_tokens_cap=threshold_cap,
        min_tail_user_messages=min_tail_users,
        tail_mode=tail_mode,
    )


class FreshContextEngine(ContextEngine):
    """Context engine that resets working context after an idle break while keeping normal compaction."""

    # Keep outer preflight floor at 0 so Hermes's _should_run_preflight_estimate
    # reaches should_compress_preflight() even for short conversations.
    protect_first_n: int = 0
    protect_last_n: int = 0
    emit_automatic_compaction_status: bool = False

    def __init__(
        self,
        *,
        config: Optional[FreshContextConfig] = None,
        compressor: Optional[ContextEngine] = None,
        runtime_probe: Optional[RuntimeStateProbe] = None,
        topic_judge: Optional[TopicContinuationJudge] = None,
        open_items_store: Optional[OpenItemsStore] = None,
        storage_dir: Optional[Path] = None,
        clock: Callable[[], float] = time.time,
        context_length: int = 200000,
        model: str = "",
    ) -> None:
        if config is None or compressor is None:
            self._hermes_cfg: dict[str, Any] = load_hermes_config_readonly()
        else:
            self._hermes_cfg = {}
        if config is not None:
            self.config: FreshContextConfig = config
        else:
            self.config = load_fresh_context_config(self._hermes_cfg)

        if compressor is not None:
            self._compressor: ContextEngine = compressor
        else:
            self._compressor = _build_default_compressor(
                model=model,
                context_length=context_length,
                hermes_cfg=self._hermes_cfg,
            )

        if runtime_probe is not None:
            self._runtime_probe: RuntimeStateProbe = runtime_probe
        else:
            self._runtime_probe = HermesRuntimeStateProbe()

        if open_items_store is not None:
            self._open_items_store: OpenItemsStore = open_items_store
        else:
            self._open_items_store = OpenItemsStore(storage_dir=storage_dir)

        self._topic_judge: Optional[TopicContinuationJudge] = topic_judge
        self._clock: Callable[[], float] = clock
        self._session_id: str = ""
        self._session_key: str = ""
        self._session_db: Any = None
        self._persistence: Any = None
        self._last_decision: Optional[ResetDecision] = None
        self._last_compression_made_progress: bool = False
        self.fresh_context_resets: int = 0
        self.model_thresholds: dict[str, float] = dict(
            getattr(self._compressor, "model_thresholds", {}) or {}
        )
        self._sync_from_compressor()

    @property
    def name(self) -> str:
        return "fresh-context"

    # Compressor state that Hermes reads from agent.context_compressor (prompt-cache edge gate,
    # turn preflight, compaction commit). These forward reads and writes to the wrapped compressor
    # so Hermes sees and updates its real values. A missing attribute on the wrapped compressor
    # raises AttributeError, so Hermes's getattr(..., default) reads fall back to their defaults.
    # get_active_compression_failure_cooldown is deliberately not forwarded: Hermes's turn-start
    # preflight skips should_compress_preflight() while it returns a cooldown, which would block
    # the idle reset (it makes no summary call). The wrapped compress() still honours the cooldown.
    @property
    def awaiting_real_usage_after_compression(self) -> bool:
        return self._compressor.awaiting_real_usage_after_compression

    @awaiting_real_usage_after_compression.setter
    def awaiting_real_usage_after_compression(self, value: bool) -> None:
        self._compressor.awaiting_real_usage_after_compression = value

    @property
    def last_compression_rough_tokens(self) -> int:
        return self._compressor.last_compression_rough_tokens

    @last_compression_rough_tokens.setter
    def last_compression_rough_tokens(self, value: int) -> None:
        self._compressor.last_compression_rough_tokens = value

    @property
    def summary_target_ratio(self) -> float:
        return self._compressor.summary_target_ratio

    @summary_target_ratio.setter
    def summary_target_ratio(self, value: float) -> None:
        self._compressor.summary_target_ratio = value

    @property
    def tail_mode(self) -> str:
        return self._compressor.tail_mode

    @tail_mode.setter
    def tail_mode(self, value: str) -> None:
        self._compressor.tail_mode = value

    @property
    def tail_token_budget(self) -> int:
        return self._compressor.tail_token_budget

    @tail_token_budget.setter
    def tail_token_budget(self, value: int) -> None:
        self._compressor.tail_token_budget = value

    @property
    def _is_context_summary_message(self) -> Callable[[Any], bool]:
        return self._compressor._is_context_summary_message

    def _sync_from_compressor(self) -> None:
        self.last_prompt_tokens = int(getattr(self._compressor, "last_prompt_tokens", 0) or 0)
        self.last_completion_tokens = int(
            getattr(self._compressor, "last_completion_tokens", 0) or 0
        )
        self.last_total_tokens = int(getattr(self._compressor, "last_total_tokens", 0) or 0)
        self.context_length = int(getattr(self._compressor, "context_length", 0) or 0)
        self.threshold_tokens = int(getattr(self._compressor, "threshold_tokens", 0) or 0)
        self.threshold_percent = float(getattr(self._compressor, "threshold_percent", 0.50) or 0.50)
        self.compression_count = int(getattr(self._compressor, "compression_count", 0) or 0)

    def _read_timestamp_lookup(self) -> Optional[dict[str, float]]:
        """Best-effort lookup of message_uid -> timestamp from persistence if live dicts lack timestamps."""
        if self._persistence is None or not self._session_id:
            return None
        try:
            rows: Any = self._persistence.messages.read_transcript(self._session_id)
            lookup: dict[str, float] = {}
            for row in rows:
                uid: Any = getattr(row, "message_uid", None)
                ts: Any = getattr(row, "timestamp", None)
                if isinstance(uid, str) and uid and isinstance(ts, (int, float)):
                    lookup[uid] = float(ts)
            return lookup
        except Exception as exc:
            logger.debug("Persistence timestamp lookup skipped: %s", exc)
            return None

    def _needs_timestamp_lookup(self, messages: list[dict[str, Any]]) -> bool:
        for msg in messages:
            if isinstance(msg, Mapping) and msg.get("role") in ("user", "assistant"):
                if msg.get("timestamp") is None and msg.get("message_uid"):
                    return True
        return False

    def _evaluate_with_timestamps(
        self, messages: list[dict[str, Any]]
    ) -> tuple[ResetDecision, Optional[dict[str, float]]]:
        lookup: Optional[dict[str, float]] = None
        if self._needs_timestamp_lookup(messages):
            lookup = self._read_timestamp_lookup()
        decision: ResetDecision = evaluate_reset(
            messages,
            config=self.config,
            runtime_probe=self._runtime_probe,
            topic_judge=self._topic_judge,
            session_id=self._session_id,
            session_key=self._session_key,
            now_ts=self._clock(),
            timestamp_lookup=lookup,
        )
        return (decision, lookup)

    def _conversation_key(self) -> str:
        """Stable per-conversation storage key across resets (conversation_id, else session_id)."""
        if self._session_key:
            return self._session_key
        return self._session_id

    def _read_open_items_for_handoff(self) -> tuple[list[str], bool]:
        """Read non-expired open items for the current conversation; fails open to ([], False)."""
        if not self.config.open_items_enabled:
            return ([], False)
        conv_key: str = self._conversation_key()
        if not conv_key:
            return ([], False)
        try:
            stored: list[OpenItem] = self._open_items_store.list_items(
                conv_key,
                now=self._clock(),
                max_age_days=self.config.open_items_max_age_days,
            )
            formatted: list[str] = []
            any_shortened: bool = False
            for item in stored:
                line, was_shortened = format_open_item_for_handoff(
                    item,
                    max_chars=self.config.open_items_max_item_chars,
                )
                formatted.append(line)
                if was_shortened:
                    any_shortened = True
            return (formatted, any_shortened)
        except Exception as exc:
            logger.warning("fresh-context open_items read failed; failing open: %s", exc)
            return ([], False)

    def _build_fresh_messages(
        self,
        messages: list[dict[str, Any]],
        decision: ResetDecision,
        timestamp_lookup: Optional[Mapping[str, float]] = None,
    ) -> list[dict[str, Any]]:
        if decision.incoming_index is None:
            return messages
        incoming_idx: int = decision.incoming_index
        prior: list[dict[str, Any]] = messages[:incoming_idx]
        incoming_copy: dict[str, Any] = _clean_copy_for_compaction(messages[incoming_idx])

        result: list[dict[str, Any]] = []
        if prior and isinstance(prior[0], Mapping) and prior[0].get("role") == "system":
            result.append(_clean_copy_for_compaction(prior[0]))
            non_system_prior: list[dict[str, Any]] = prior[1:]
        else:
            non_system_prior = prior

        recorded_open_items, open_items_shortened = self._read_open_items_for_handoff()
        items: HandoffItems = collect_handoff_items(
            non_system_prior,
            decision.pending,
            open_items=recorded_open_items,
            open_items_shortened=open_items_shortened,
        )
        handoff_text: str = build_handoff_text(
            items,
            max_chars=self.config.max_handoff_chars,
            always_include_search_pointer=self.config.always_include_search_pointer,
            open_items_enabled=self.config.open_items_enabled,
        )
        handoff_msg: Optional[dict[str, Any]] = make_handoff_message(handoff_text)
        if handoff_msg is not None:
            result.append(handoff_msg)

        reply_idx, reply_msg = _find_last_visible_assistant_reply(messages, incoming_idx)
        if reply_msg is not None and reply_idx is not None:
            reply_copy: dict[str, Any] = _clean_copy_for_compaction(reply_msg)
            if reply_copy.get("timestamp") is None and timestamp_lookup is not None:
                uid: Any = reply_copy.get("message_uid")
                if isinstance(uid, str) and uid in timestamp_lookup:
                    reply_copy["timestamp"] = timestamp_lookup[uid]
            # Tag both carried tail rows when the reply sits directly before the incoming
            # turn so Hermes's archive_and_compact rewinds the durable original instead of
            # keeping both compacted=1 and active=1 copies in DISPLAY and session_search.
            if reply_idx == incoming_idx - 1:
                reply_copy[_COMPACTION_TAIL_MARKER] = True
                incoming_copy[_COMPACTION_TAIL_MARKER] = True
            result.append(reply_copy)

        result.append(incoming_copy)
        return result

    def _would_shrink_or_match(
        self,
        original: list[dict[str, Any]],
        candidate: list[dict[str, Any]],
    ) -> bool:
        if len(candidate) > len(original):
            return False
        if len(candidate) == len(original):
            return _estimate_chars(candidate) < _estimate_chars(original)
        return _estimate_chars(candidate) <= _estimate_chars(original)

    def update_from_response(self, usage: dict[str, Any]) -> None:
        try:
            self._compressor.update_from_response(usage)
            self._sync_from_compressor()
        except Exception as exc:
            logger.warning("fresh-context update_from_response failed: %s", exc)

    def should_compress(self, prompt_tokens: Optional[int] = None) -> bool:
        try:
            return bool(self._compressor.should_compress(prompt_tokens))
        except Exception as exc:
            logger.warning("fresh-context should_compress failed; failing open: %s", exc)
            return False

    def should_compress_info(
        self, prompt_tokens: Optional[int] = None
    ) -> tuple[bool, Optional[str]]:
        try:
            return self._compressor.should_compress_info(prompt_tokens)
        except Exception as exc:
            logger.warning("fresh-context should_compress_info failed; failing open: %s", exc)
            return (False, None)

    def should_compress_preflight(self, messages: list[dict[str, Any]]) -> bool:
        """Return True when the idle gap / overnight boundary fired with nothing pending."""
        try:
            decision, lookup = self._evaluate_with_timestamps(messages)
            self._last_decision = decision
            if not decision.should_reset:
                if decision.reason == "pending_state_blocks_reset":
                    logger.info(
                        "fresh-context blocked: reason=%s gap_s=%s pending=%s session_id=%s session_key=%s",
                        decision.reason,
                        decision.gap_seconds,
                        ",".join(decision.pending.reasons),
                        self._session_id,
                        self._session_key,
                    )
                return False
            candidate: list[dict[str, Any]] = self._build_fresh_messages(
                messages, decision, timestamp_lookup=lookup
            )
            return self._would_shrink_or_match(messages, candidate)
        except Exception as exc:
            logger.warning("fresh-context should_compress_preflight failed; failing open: %s", exc)
            return False

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
        bypass_cooldown: bool = False,
    ) -> list[dict[str, Any]]:
        """Reset to a short handoff on a qualifying break, else delegate to ContextCompressor."""
        self._last_compression_made_progress = False
        if not force and not focus_topic:
            try:
                decision, lookup = self._evaluate_with_timestamps(messages)
                self._last_decision = decision
                if decision.should_reset:
                    candidate: list[dict[str, Any]] = self._build_fresh_messages(
                        messages, decision, timestamp_lookup=lookup
                    )
                    if self._would_shrink_or_match(messages, candidate):
                        self.fresh_context_resets += 1
                        self._last_compression_made_progress = True
                        logger.info(
                            "fresh-context reset: reason=%s gap_s=%s messages=%d->%d",
                            decision.reason,
                            decision.gap_seconds,
                            len(messages),
                            len(candidate),
                        )
                        return candidate
            except Exception as exc:
                logger.warning(
                    "fresh-context reset failed; leaving conversation untouched: %s", exc
                )
                return messages

        # Normal size-based compaction or manual /compress delegates to built-in compressor.
        try:
            result: list[dict[str, Any]] = self._delegate_compress(
                messages,
                current_tokens=current_tokens,
                focus_topic=focus_topic,
                force=force,
                memory_context=memory_context,
                bypass_cooldown=bypass_cooldown,
            )
            self._sync_from_compressor()
            self._last_compression_made_progress = bool(
                getattr(self._compressor, "_last_compression_made_progress", result != messages)
            )
            return result
        except Exception as exc:
            logger.warning("fresh-context delegated compress failed; failing open: %s", exc)
            return messages

    def _delegate_compress(
        self,
        messages: list[dict[str, Any]],
        *,
        current_tokens: Optional[int],
        focus_topic: Optional[str],
        force: bool,
        memory_context: str,
        bypass_cooldown: bool,
    ) -> list[dict[str, Any]]:
        import inspect

        sig: inspect.Signature = inspect.signature(self._compressor.compress)
        kwargs: dict[str, Any] = {}
        optional_args: dict[str, Any] = {
            "current_tokens": current_tokens,
            "focus_topic": focus_topic,
            "force": force,
            "memory_context": memory_context,
            "bypass_cooldown": bypass_cooldown,
        }
        for key, value in optional_args.items():
            if key in sig.parameters:
                kwargs[key] = value
        return self._compressor.compress(messages, **kwargs)

    def prune_tool_results_only(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        *,
        cold_cache: bool = False,
        turn_start: Optional[int] = None,
    ) -> tuple[list[dict[str, Any]], int]:
        try:
            return self._compressor.prune_tool_results_only(
                messages,
                current_tokens=current_tokens,
                cold_cache=cold_cache,
                turn_start=turn_start,
            )
        except Exception as exc:
            logger.debug("fresh-context prune_tool_results_only failed; failing open: %s", exc)
            return (messages, 0)

    def bind_session_state(
        self,
        session_db: Any = None,
        session_id: str = "",
        *,
        persistence: Any = None,
    ) -> None:
        self._session_db = session_db
        self._session_id = session_id or ""
        self._persistence = persistence
        try:
            bind_fn: Any = getattr(self._compressor, "bind_session_state", None)
            if callable(bind_fn):
                bind_fn(session_db=session_db, session_id=self._session_id, persistence=persistence)
        except Exception as exc:
            logger.debug("fresh-context bind_session_state forward failed: %s", exc)

    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        """Delegate manual /compress preflight guard to the wrapped compressor."""
        try:
            return bool(self._compressor.has_content_to_compress(messages))
        except Exception as exc:
            logger.debug("fresh-context has_content_to_compress failed; failing open: %s", exc)
            return True

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        prev_session_id: str = self._session_id
        self._session_id = session_id or self._session_id
        conv_id: Any = kwargs.get("conversation_id")
        if isinstance(conv_id, str) and conv_id:
            self._session_key = conv_id
        elif (
            kwargs.get("boundary_reason") != "compression"
            and session_id
            and prev_session_id
            and session_id != prev_session_id
        ):
            self._session_key = ""
        logger.info(
            "fresh-context session_start: session_id=%s conversation_id=%s scope_id=%s",
            self._session_id,
            conv_id,
            self._session_key,
        )
        if "persistence" in kwargs and kwargs.get("persistence") is not None:
            self._persistence = kwargs.get("persistence")
        if "session_db" in kwargs and kwargs.get("session_db") is not None:
            self._session_db = kwargs.get("session_db")
        try:
            self._compressor.on_session_start(session_id, **kwargs)
        except Exception as exc:
            logger.debug("fresh-context on_session_start forward failed: %s", exc)

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        try:
            self._compressor.on_session_end(session_id, messages)
        except Exception as exc:
            logger.debug("fresh-context on_session_end forward failed: %s", exc)

    def on_session_reset(self) -> None:
        super().on_session_reset()
        self._session_key = ""
        self._last_decision = None
        self.fresh_context_resets = 0
        try:
            self._compressor.on_session_reset()
            self._sync_from_compressor()
        except Exception as exc:
            logger.debug("fresh-context on_session_reset forward failed: %s", exc)

    def update_model(
        self,
        model: str,
        context_length: int,
        base_url: str = "",
        api_key: str = "",
        provider: str = "",
        api_mode: str = "",
    ) -> None:
        if hasattr(self._compressor, "model_thresholds"):
            self._compressor.model_thresholds = dict(self.model_thresholds)
        self._compressor.update_model(
            model=model,
            context_length=context_length,
            base_url=base_url,
            api_key=api_key,
            provider=provider,
            api_mode=api_mode,
        )
        self._sync_from_compressor()

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Expose the static open_items tool schema when open items tracking is enabled."""
        try:
            if not self.config.open_items_enabled:
                return []
            return [
                build_open_items_tool_schema(
                    self.config.open_items_max_item_chars,
                    self.config.open_items_max_stored_chars,
                )
            ]
        except Exception as exc:
            logger.warning("fresh-context get_tool_schemas failed; failing open: %s", exc)
            return []

    def handle_tool_call(
        self,
        name: str,
        args: dict[str, Any],
        **kwargs: Any,
    ) -> str:
        """Handle calls to the open_items tool. Always returns a JSON string and fails open."""
        if name != OPEN_ITEMS_TOOL_NAME:
            return json.dumps({"ok": False, "error": f"Unknown context engine tool: {name}"})
        if not self.config.open_items_enabled:
            return json.dumps({"ok": False, "error": "open_items is disabled"})

        try:
            if not isinstance(args, Mapping):
                return json.dumps({"ok": False, "error": "Tool arguments must be a JSON object."})
            action: str = str(args.get("action") or "").strip().lower()
            conv_key: str = self._conversation_key()
            if not conv_key:
                return json.dumps({"ok": False, "error": "No active conversation id."})
            now_ts: float = float(self._clock())

            if action == "list":
                items: list[OpenItem] = self._open_items_store.list_items(
                    conv_key,
                    now=now_ts,
                    max_age_days=self.config.open_items_max_age_days,
                )
                return json.dumps(
                    {
                        "ok": True,
                        "action": "list",
                        "items": [item.to_dict() for item in items],
                        "count": len(items),
                    },
                    ensure_ascii=False,
                )

            if action == "add":
                raw_text: Any = args.get("text")
                if not isinstance(raw_text, str):
                    return json.dumps(
                        {"ok": False, "action": "add", "error": "Provide a non-empty 'text' string."}
                    )
                payload: dict[str, Any] = self._open_items_store.add_item(
                    conv_key,
                    raw_text,
                    now=now_ts,
                    max_items=self.config.open_items_max_items,
                    max_stored_chars=self.config.open_items_max_stored_chars,
                    max_age_days=self.config.open_items_max_age_days,
                )
                return json.dumps(payload, ensure_ascii=False)

            if action == "resolve":
                raw_id: Any = args.get("id")
                raw_text = args.get("text")
                text_arg: str = ""
                if isinstance(raw_text, str):
                    text_arg = raw_text
                id_arg: str = ""
                if raw_id is not None and not isinstance(raw_id, bool):
                    id_arg = str(raw_id)
                payload = self._open_items_store.resolve_item(
                    conv_key,
                    item_id=id_arg,
                    text=text_arg,
                    now=now_ts,
                    max_age_days=self.config.open_items_max_age_days,
                )
                return json.dumps(payload, ensure_ascii=False)

            return json.dumps(
                {
                    "ok": False,
                    "error": f"Invalid action {action!r}; expected one of 'add', 'resolve', 'list'.",
                }
            )
        except Exception as exc:
            logger.warning("fresh-context handle_tool_call(%s) failed; failing open: %s", name, exc)
            return json.dumps({"ok": False, "error": f"open_items error: {exc}"})

    def get_status(self) -> dict[str, Any]:
        status: dict[str, Any] = super().get_status()
        status["fresh_context_resets"] = self.fresh_context_resets
        status["gap_minutes"] = self.config.gap_minutes
        status["open_items_enabled"] = self.config.open_items_enabled
        if self._last_decision is not None:
            status["last_reset_reason"] = self._last_decision.reason
        return status

    def clone_for_agent(self) -> "FreshContextEngine":
        """Build an isolated per-agent copy without deep-copying DB handles or locks."""
        inner_clone: ContextEngine
        try:
            inner_clone = _build_default_compressor(
                model=str(getattr(self._compressor, "model", "") or ""),
                context_length=self.context_length,
                hermes_cfg=self._hermes_cfg,
            )
            if hasattr(inner_clone, "model_thresholds"):
                inner_clone.model_thresholds = dict(self.model_thresholds)
        except Exception:
            inner_clone = self._compressor.clone_for_agent()

        clone: FreshContextEngine = FreshContextEngine(
            config=self.config,
            compressor=inner_clone,
            runtime_probe=self._runtime_probe,
            topic_judge=self._topic_judge,
            open_items_store=self._open_items_store,
            clock=self._clock,
            context_length=self.context_length,
        )
        clone._hermes_cfg = dict(self._hermes_cfg)
        clone.model_thresholds = dict(self.model_thresholds)
        return clone
