"""Gap detection, human-message classification, pending checks, and topic-check seam."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from .config import FreshContextConfig, parse_hhmm

logger = logging.getLogger(__name__)

FRESH_CONTEXT_HANDOFF_PREFIX: str = "[FRESH CONTEXT HANDOFF]"

# Mirrors gateway/response_filters.py and session_rules/turns.py.
HUMAN_ALLOWED_DISPLAY_KINDS: frozenset[str] = frozenset({"", "steer"})

SYNTHETIC_USER_FLAGS: tuple[str, ...] = (
    "_todo_snapshot_synthetic",
    "_empty_recovery_synthetic",
    "_verification_stop_synthetic",
    "_pre_verify_synthetic",
    "_dropped_toolcall_nudge",
    "_compressed_summary",
)

NON_HUMAN_TEXT_PREFIXES: tuple[str, ...] = (
    "[CONTEXT COMPACTION",
    "[CONTEXT SUMMARY]:",
    FRESH_CONTEXT_HANDOFF_PREFIX,
    '[Cronjob "',
    "[IMPORTANT: Background process ",
    "[System: Your previous response was truncated",
    "[System: The previous response was cut off",
    "[System: Your previous tool call",
    "[System: Your previous response contained only internal reasoning",
    "[System: Continue now.",
    "[System: Your previous message ended the turn",
    "[Your active task list was preserved across context compression]",
    "Continue from the compressed conversation context above.",
    "You've reached the maximum number of tool-calling iterations allowed.",
    "Message from 🤖 ",
)

_FOLDED_BG_BATCH_RE: re.Pattern[str] = re.compile(
    r"^\[IMPORTANT:\s+\d+\s+background process results arrived\b"
)

_APPROVAL_ASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwould you like me to\b", re.IGNORECASE),
    re.compile(r"\bdo you want me to\b", re.IGNORECASE),
    re.compile(r"\bshall i\b", re.IGNORECASE),
    re.compile(r"\bshould i (?:proceed|go ahead|send|post|run|apply|publish|commit|delete)\b", re.IGNORECASE),
    re.compile(r"\bwant me to (?:send|post|run|apply|publish|commit|proceed)\b", re.IGNORECASE),
    re.compile(r"\bplease confirm\b", re.IGNORECASE),
    re.compile(r"\blet me know if you(?:'d| would)? (?:like|want)\b", re.IGNORECASE),
    re.compile(r"\bready (?:for me )?to (?:send|post|run|apply|publish)\b", re.IGNORECASE),
    re.compile(r"\bawaiting your (?:approval|confirmation|reply|decision)\b", re.IGNORECASE),
)

_DRAFT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?im)^\s*(?:\*\*|#+\s*)?draft(?:\s+(?:reply|message|email|post|response))?\s*:"),
    re.compile(r"\bhere(?:'s| is) (?:a |the )?(?:proposed |updated )?draft\b", re.IGNORECASE),
    re.compile(r"\bproposed (?:reply|message|email|response)\b", re.IGNORECASE),
    re.compile(r"\bsaved (?:the |a )?draft\b", re.IGNORECASE),
)

_FILE_PATH_RE: re.Pattern[str] = re.compile(
    r"(?:~|/[\w.\-]+)(?:/[\w.\-]+)+(?:\.[A-Za-z0-9]{1,10})?"
)


class TopicContinuationJudge(Protocol):
    """Seam for a future topic-continuity check (no LLM call in v1)."""

    def should_continue_topic(
        self,
        messages: Sequence[Mapping[str, Any]],
        incoming_message: Mapping[str, Any],
    ) -> bool:
        """Return True to keep existing context because the new message continues the topic."""


class RuntimeStateProbe(Protocol):
    """Read-only probe for live Hermes runtime signals (processes, subagents, approvals, clarify)."""

    def list_running_processes(
        self,
        session_id: str,
        session_key: str,
    ) -> list[dict[str, Any]]:
        """Return currently running background processes for this session."""

    def list_active_subagents(self, session_id: str) -> list[dict[str, Any]]:
        """Return currently running delegated subagents owned by this session."""

    def has_pending_approval(self, session_id: str, session_key: str) -> bool:
        """Return True if an approval prompt is currently waiting for the user."""

    def has_pending_clarify(self, session_id: str, session_key: str) -> bool:
        """Return True if a clarify prompt is currently waiting for the user."""


class HermesRuntimeStateProbe:
    """Default fail-open runtime probe reading Hermes in-process registries."""

    def list_running_processes(
        self,
        session_id: str,
        session_key: str,
    ) -> list[dict[str, Any]]:
        try:
            from tools.process_registry import process_registry

            task_arg: Optional[str] = None
            if session_id:
                task_arg = session_id
            key_arg: Optional[str] = None
            if session_key:
                key_arg = session_key
            elif session_id:
                key_arg = session_id
            if task_arg is None and key_arg is None:
                return []
            rows: Any = process_registry.list_sessions(task_id=task_arg, session_key=key_arg)
            if not isinstance(rows, list):
                return []
            running: list[dict[str, Any]] = []
            for row in rows:
                if isinstance(row, dict) and row.get("status") == "running":
                    running.append(row)
            return running
        except Exception as exc:
            logger.debug("Process registry probe unavailable: %s", exc)
            return []

    def list_active_subagents(self, session_id: str) -> list[dict[str, Any]]:
        try:
            from tools import delegate_tool_registry

            if not session_id:
                return []
            active_map: Any = getattr(delegate_tool_registry, "_active_subagents", None)
            lock: Any = getattr(delegate_tool_registry, "_active_subagents_lock", None)
            if not isinstance(active_map, dict):
                return []
            matches: list[dict[str, Any]] = []
            if lock is not None:
                with lock:
                    records: list[Any] = list(active_map.values())
            else:
                records = list(active_map.values())
            for record in records:
                if not isinstance(record, dict):
                    continue
                owner_sid: Any = record.get("owner_agent_session_id")
                owner_session: Any = record.get("owner_session_id")
                if owner_sid == session_id or owner_session == session_id:
                    matches.append(
                        {
                            "subagent_id": str(record.get("subagent_id") or ""),
                            "goal": str(record.get("goal") or ""),
                            "status": str(record.get("status") or "running"),
                        }
                    )
            return matches
        except Exception as exc:
            logger.debug("Delegate registry probe unavailable: %s", exc)
            return []

    def has_pending_approval(self, session_id: str, session_key: str) -> bool:
        try:
            from tools import approval

            keys: list[str] = [k for k in (session_key, session_id) if k]
            if not keys:
                return False
            check_fn: Any = getattr(approval, "has_pending_gateway_approval", None)
            if callable(check_fn):
                for key in keys:
                    if bool(check_fn(key)):
                        return True
                return False
            queues: Any = getattr(approval, "_gateway_queues", None)
            lock: Any = getattr(approval, "_lock", None)
            if not isinstance(queues, dict):
                return False
            if lock is not None:
                with lock:
                    for key in keys:
                        if queues.get(key):
                            return True
                    return False
            for key in keys:
                if queues.get(key):
                    return True
            return False
        except Exception as exc:
            logger.debug("Approval probe unavailable: %s", exc)
            return False

    def has_pending_clarify(self, session_id: str, session_key: str) -> bool:
        try:
            from tools import clarify_gateway

            keys: list[str] = [k for k in (session_key, session_id) if k]
            if not keys:
                return False
            for key in keys:
                entry: Any = clarify_gateway.get_pending_for_session(
                    key, include_choice_prompts=True
                )
                if entry is not None:
                    return True
            return False
        except Exception as exc:
            logger.debug("Clarify probe unavailable: %s", exc)
            return False


@dataclass
class PendingState:
    """Result of checking whether anything open blocks a fresh-context reset."""

    is_pending: bool = False
    reasons: list[str] = field(default_factory=list)
    running_jobs: list[dict[str, str]] = field(default_factory=list)
    stale_jobs: list[dict[str, str]] = field(default_factory=list)
    open_drafts: list[str] = field(default_factory=list)
    pending_decisions: list[str] = field(default_factory=list)


@dataclass
class ResetDecision:
    """Outcome of evaluating whether the current turn should start with fresh context."""

    should_reset: bool
    reason: str
    gap_seconds: Optional[float] = None
    previous_human_index: Optional[int] = None
    incoming_index: Optional[int] = None
    pending: PendingState = field(default_factory=PendingState)


def extract_message_text(content: Any) -> str:
    """Flatten string or multimodal content parts into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                if part:
                    chunks.append(part)
            elif isinstance(part, Mapping):
                part_type: str = str(part.get("type") or "").strip().lower()
                if part_type in {"image", "image_url", "input_image", "audio", "input_audio"}:
                    continue
                for key in ("text", "content", "input_text", "output_text"):
                    val: Any = part.get(key)
                    if isinstance(val, str) and val:
                        chunks.append(val)
                        break
        return "\n".join(chunks)
    return str(content)


def _strip_leading_gateway_timestamp(text: str) -> str:
    """Remove a leading '[YYYY-MM-DD HH:MM ...]' gateway timestamp if present."""
    stripped: str = text.lstrip()
    match: Optional[re.Match[str]] = re.match(
        r"^\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?[^\]]*\]\s*",
        stripped,
    )
    if match is not None:
        return stripped[match.end():]
    return stripped


def is_human_message(message: Any) -> bool:
    """Return True iff message is a genuine human-authored user turn."""
    if not isinstance(message, Mapping):
        return False
    if message.get("role") != "user":
        return False

    for flag in SYNTHETIC_USER_FLAGS:
        if message.get(flag):
            return False

    display_kind: Any = message.get("display_kind")
    if display_kind is not None:
        if not isinstance(display_kind, str) or display_kind not in HUMAN_ALLOWED_DISPLAY_KINDS:
            return False

    metadata: Any = message.get("display_metadata")
    if isinstance(metadata, Mapping):
        if metadata.get("model_only"):
            return False
        if metadata.get("notification_category"):
            return False
        author: Any = metadata.get("author")
        if isinstance(author, Mapping) and author.get("is_bot"):
            return False

    raw_text: str = extract_message_text(message.get("content")).strip()
    if not raw_text:
        return False

    cleaned: str = _strip_leading_gateway_timestamp(raw_text)
    if not cleaned:
        return False

    if cleaned.startswith(NON_HUMAN_TEXT_PREFIXES):
        return False
    if _FOLDED_BG_BATCH_RE.match(cleaned) is not None:
        return False

    return True


def message_timestamp(
    message: Mapping[str, Any],
    *,
    timestamp_lookup: Optional[Mapping[str, float]] = None,
) -> Optional[float]:
    """Read an epoch-second float timestamp from the message dict or uid lookup."""
    raw: Any = message.get("timestamp")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if raw > 0:
            return float(raw)
    if timestamp_lookup is not None:
        uid: Any = message.get("message_uid")
        if isinstance(uid, str) and uid in timestamp_lookup:
            looked_up: float = timestamp_lookup[uid]
            if looked_up > 0:
                return float(looked_up)
    return None


def _crossed_local_hour_boundary(
    prev_ts: float,
    now_ts: float,
    reset_hour: int,
    *,
    tz_factory: Callable[[float], datetime] = datetime.fromtimestamp,
) -> bool:
    """Return True when local wall-clock time crossed reset_hour:00 between prev_ts and now_ts."""
    if now_ts <= prev_ts:
        return False
    prev_dt: datetime = tz_factory(prev_ts)
    now_dt: datetime = tz_factory(now_ts)
    candidate: datetime = prev_dt.replace(hour=reset_hour, minute=0, second=0, microsecond=0)
    if candidate <= prev_dt:
        candidate = candidate + timedelta(days=1)
    return candidate <= now_dt


def _crossed_quiet_hours(
    prev_ts: float,
    now_ts: float,
    start_str: str,
    end_str: str,
    *,
    tz_factory: Callable[[float], datetime] = datetime.fromtimestamp,
) -> bool:
    """Return True when prev_ts..now_ts spans the end of a configured quiet-hours window."""
    parsed_start: Optional[Tuple[int, int]] = parse_hhmm(start_str)
    parsed_end: Optional[Tuple[int, int]] = parse_hhmm(end_str)
    if parsed_start is None or parsed_end is None:
        return False
    if now_ts <= prev_ts:
        return False
    prev_dt: datetime = tz_factory(prev_ts)
    now_dt: datetime = tz_factory(now_ts)
    end_hour, end_minute = parsed_end
    boundary: datetime = prev_dt.replace(hour=end_hour, minute=end_minute, second=0, microsecond=0)
    if boundary <= prev_dt:
        boundary = boundary + timedelta(days=1)
    return boundary <= now_dt


def check_time_trigger(
    prev_ts: float,
    now_ts: float,
    config: FreshContextConfig,
    *,
    tz_factory: Callable[[float], datetime] = datetime.fromtimestamp,
) -> Optional[str]:
    """Return trigger reason string if time gap or quiet/overnight boundary fired, else None."""
    gap_seconds: float = now_ts - prev_ts
    if gap_seconds < 0:
        return None

    if config.gap_minutes > 0 and gap_seconds >= config.gap_minutes * 60:
        return "gap_reached"

    min_overnight_seconds: float = config.overnight_min_gap_minutes * 60
    if gap_seconds < min_overnight_seconds:
        return None

    if config.quiet_hours_start is not None and config.quiet_hours_end is not None:
        if _crossed_quiet_hours(
            prev_ts,
            now_ts,
            config.quiet_hours_start,
            config.quiet_hours_end,
            tz_factory=tz_factory,
        ):
            return "quiet_hours_crossed"

    if config.overnight_reset_hour is not None:
        if _crossed_local_hour_boundary(
            prev_ts,
            now_ts,
            config.overnight_reset_hour,
            tz_factory=tz_factory,
        ):
            return "overnight_boundary_crossed"

    return None


def _has_unanswered_tool_calls(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Return True if any assistant tool_calls lack a matching tool result message."""
    pending_ids: set[str] = set()
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role: Any = msg.get("role")
        if role == "assistant":
            tool_calls: Any = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for call in tool_calls:
                    if isinstance(call, Mapping):
                        call_id: Any = call.get("id") or call.get("call_id")
                        if isinstance(call_id, str) and call_id:
                            pending_ids.add(call_id)
        elif role == "tool":
            result_id: Any = msg.get("tool_call_id")
            if isinstance(result_id, str) and result_id in pending_ids:
                pending_ids.remove(result_id)
    return len(pending_ids) > 0


def _ends_with_question(text: str) -> bool:
    """Return True when the assistant's closing non-empty line ends with a question mark."""
    lines: list[str] = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    tail: str = lines[-1].rstrip(" \"')]*_`")
    return tail.endswith("?")


def _matches_approval_ask(text: str) -> bool:
    tail_window: str = text[-500:]
    for pattern in _APPROVAL_ASK_PATTERNS:
        if pattern.search(tail_window) is not None:
            return True
    return False


def _matches_draft(text: str) -> bool:
    for pattern in _DRAFT_PATTERNS:
        if pattern.search(text) is not None:
            return True
    return False


def _extract_paths(text: str) -> list[str]:
    found: list[str] = []
    for match in _FILE_PATH_RE.findall(text):
        if match not in found:
            found.append(match)
        if len(found) >= 3:
            break
    return found


def _assistant_messages_to_inspect(
    messages: Sequence[Mapping[str, Any]],
    previous_human_index: Optional[int],
    incoming_index: int,
) -> list[Mapping[str, Any]]:
    """Collect the last visible assistant reply after previous_human_index and the latest overall."""
    candidates: list[Mapping[str, Any]] = []
    prior: Sequence[Mapping[str, Any]] = messages[:incoming_index]

    # 1) Very last visible assistant reply before the incoming message.
    last_overall: Optional[Mapping[str, Any]] = None
    for msg in reversed(prior):
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") != "assistant":
            continue
        if msg.get("display_kind") in {"hidden", "failed_turn"}:
            continue
        if extract_message_text(msg.get("content")).strip():
            last_overall = msg
            break

    # 2) Last visible assistant reply to the previous human turn (before any cron/internal turns).
    last_after_human: Optional[Mapping[str, Any]] = None
    if previous_human_index is not None:
        for idx in range(previous_human_index + 1, incoming_index):
            msg = messages[idx]
            if not isinstance(msg, Mapping):
                continue
            if msg.get("role") == "user":
                break
            if msg.get("role") == "assistant" and msg.get("display_kind") not in {"hidden", "failed_turn"}:
                if extract_message_text(msg.get("content")).strip():
                    last_after_human = msg

    if last_after_human is not None:
        candidates.append(last_after_human)
    if last_overall is not None and last_overall is not last_after_human:
        candidates.append(last_overall)
    return candidates


def detect_pending_state(
    messages: Sequence[Mapping[str, Any]],
    *,
    previous_human_index: Optional[int],
    incoming_index: int,
    config: FreshContextConfig,
    runtime_probe: Optional[RuntimeStateProbe] = None,
    session_id: str = "",
    session_key: str = "",
) -> PendingState:
    """Detect runtime and transcript conditions that should prevent a fresh-context reset."""
    state: PendingState = PendingState()
    prior: Sequence[Mapping[str, Any]] = messages[:incoming_index]

    # 1. Transcript: unanswered tool calls.
    if _has_unanswered_tool_calls(prior):
        state.is_pending = True
        state.reasons.append("unanswered_tool_calls")

    # 2. Runtime probes (processes, subagents, approvals, clarify).
    if runtime_probe is not None:
        max_age_seconds: float = config.stale_process_max_age_hours * 3600.0
        for proc in runtime_probe.list_running_processes(session_id, session_key):
            proc_id: str = str(proc.get("session_id") or proc.get("id") or "unknown")
            command: str = str(proc.get("command") or "").strip()[:80]
            uptime: Any = proc.get("uptime_seconds")
            is_stale: bool = False
            if max_age_seconds > 0 and isinstance(uptime, (int, float)) and not isinstance(uptime, bool):
                if float(uptime) >= max_age_seconds:
                    is_stale = True
            summary: dict[str, str] = {"id": proc_id, "command": command}
            if is_stale:
                state.stale_jobs.append(summary)
            else:
                state.running_jobs.append(summary)
                state.is_pending = True
                state.reasons.append(f"running_process:{proc_id}")

        for sub in runtime_probe.list_active_subagents(session_id):
            sub_id: str = str(sub.get("subagent_id") or "unknown")
            goal: str = str(sub.get("goal") or "").strip()[:80]
            state.running_jobs.append({"id": sub_id, "command": f"subagent: {goal}"})
            state.is_pending = True
            state.reasons.append(f"active_subagent:{sub_id}")

        if runtime_probe.has_pending_approval(session_id, session_key):
            state.is_pending = True
            state.reasons.append("pending_approval")

        if runtime_probe.has_pending_clarify(session_id, session_key):
            state.is_pending = True
            state.reasons.append("pending_clarify")

    # 3. Transcript: assistant question / confirmation ask / unapproved draft.
    assistant_msgs: list[Mapping[str, Any]] = _assistant_messages_to_inspect(
        messages, previous_human_index, incoming_index
    )
    for assistant_msg in assistant_msgs:
        text: str = extract_message_text(assistant_msg.get("content")).strip()
        if not text:
            continue
        if config.check_assistant_draft and _matches_draft(text):
            paths: list[str] = _extract_paths(text)
            if paths:
                draft_label: str = f"Unapproved draft ({', '.join(paths)})"
            else:
                draft_label = "Unapproved draft in previous assistant reply"
            state.open_drafts.append(draft_label)
            state.is_pending = True
            state.reasons.append("unapproved_draft")
        if config.check_assistant_question:
            if _ends_with_question(text):
                state.is_pending = True
                state.reasons.append("unanswered_assistant_question")
            elif _matches_approval_ask(text):
                state.is_pending = True
                state.reasons.append("pending_confirmation_ask")

    return state


def evaluate_reset(
    messages: Sequence[Mapping[str, Any]],
    *,
    config: FreshContextConfig,
    runtime_probe: Optional[RuntimeStateProbe] = None,
    topic_judge: Optional[TopicContinuationJudge] = None,
    session_id: str = "",
    session_key: str = "",
    now_ts: Optional[float] = None,
    timestamp_lookup: Optional[Mapping[str, float]] = None,
    tz_factory: Callable[[float], datetime] = datetime.fromtimestamp,
) -> ResetDecision:
    """Decide whether to start the working context fresh before answering the latest turn."""
    if not messages or len(messages) < config.min_messages_to_reset:
        return ResetDecision(should_reset=False, reason="too_few_messages")

    incoming_index: int = len(messages) - 1
    incoming_msg: Mapping[str, Any] = messages[incoming_index]
    if not is_human_message(incoming_msg):
        return ResetDecision(
            should_reset=False,
            reason="incoming_not_human",
            incoming_index=incoming_index,
        )

    previous_human_index: Optional[int] = None
    for idx in range(incoming_index - 1, -1, -1):
        if is_human_message(messages[idx]):
            previous_human_index = idx
            break

    if previous_human_index is None:
        return ResetDecision(
            should_reset=False,
            reason="no_previous_human_message",
            incoming_index=incoming_index,
        )

    prev_ts: Optional[float] = message_timestamp(
        messages[previous_human_index], timestamp_lookup=timestamp_lookup
    )
    if prev_ts is None:
        return ResetDecision(
            should_reset=False,
            reason="missing_previous_timestamp",
            previous_human_index=previous_human_index,
            incoming_index=incoming_index,
        )

    current_ts: Optional[float] = message_timestamp(incoming_msg, timestamp_lookup=timestamp_lookup)
    if current_ts is None:
        current_ts = now_ts
    if current_ts is None:
        return ResetDecision(
            should_reset=False,
            reason="missing_current_timestamp",
            previous_human_index=previous_human_index,
            incoming_index=incoming_index,
        )

    gap_seconds: float = current_ts - prev_ts
    time_reason: Optional[str] = check_time_trigger(
        prev_ts, current_ts, config, tz_factory=tz_factory
    )
    if time_reason is None:
        return ResetDecision(
            should_reset=False,
            reason="gap_not_reached",
            gap_seconds=gap_seconds,
            previous_human_index=previous_human_index,
            incoming_index=incoming_index,
        )

    pending: PendingState = detect_pending_state(
        messages,
        previous_human_index=previous_human_index,
        incoming_index=incoming_index,
        config=config,
        runtime_probe=runtime_probe,
        session_id=session_id,
        session_key=session_key,
    )
    if pending.is_pending:
        return ResetDecision(
            should_reset=False,
            reason="pending_state_blocks_reset",
            gap_seconds=gap_seconds,
            previous_human_index=previous_human_index,
            incoming_index=incoming_index,
            pending=pending,
        )

    if topic_judge is not None:
        if bool(topic_judge.should_continue_topic(messages[:incoming_index], incoming_msg)):
            return ResetDecision(
                should_reset=False,
                reason="topic_continuation_veto",
                gap_seconds=gap_seconds,
                previous_human_index=previous_human_index,
                incoming_index=incoming_index,
                pending=pending,
            )

    return ResetDecision(
        should_reset=True,
        reason=time_reason,
        gap_seconds=gap_seconds,
        previous_human_index=previous_human_index,
        incoming_index=incoming_index,
        pending=pending,
    )
