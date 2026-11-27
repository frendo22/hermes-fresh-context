"""Configuration model and loader for the fresh-context engine plugin."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_GAP_MINUTES: int = 180
DEFAULT_OVERNIGHT_MIN_GAP_MINUTES: int = 30
DEFAULT_MAX_HANDOFF_CHARS: int = 1200
DEFAULT_MIN_MESSAGES_TO_RESET: int = 2
DEFAULT_STALE_PROCESS_MAX_AGE_HOURS: float = 24.0
DEFAULT_OPEN_ITEMS_ENABLED: bool = True
DEFAULT_OPEN_ITEMS_MAX_ITEMS: int = 20
DEFAULT_OPEN_ITEMS_MAX_ITEM_CHARS: int = 200
DEFAULT_OPEN_ITEMS_MAX_STORED_CHARS: int = 4000
DEFAULT_OPEN_ITEMS_MAX_AGE_DAYS: float = 14.0


def parse_hhmm(value: Any) -> Optional[Tuple[int, int]]:
    """Parse an HH:MM 24-hour clock string into (hour, minute), or None if invalid."""
    if not isinstance(value, str):
        return None
    stripped: str = value.strip()
    parts: list[str] = stripped.split(":")
    if len(parts) != 2:
        return None
    try:
        hour: int = int(parts[0])
        minute: int = int(parts[1])
    except ValueError:
        return None
    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        return None
    return (hour, minute)


def _coerce_int(value: Any, default: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed: int = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if parsed < minimum:
        return minimum
    return parsed


def _coerce_float(value: Any, default: float, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    try:
        parsed: float = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    if parsed < minimum:
        return minimum
    return parsed


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered: str = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return default


def _coerce_optional_hour(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed: int = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed < 0 or parsed > 23:
        return None
    return parsed


@dataclass(frozen=True)
class FreshContextConfig:
    """Settings read from the `fresh_context` block in Hermes config.yaml."""

    gap_minutes: int = DEFAULT_GAP_MINUTES
    quiet_hours_start: Optional[str] = None
    quiet_hours_end: Optional[str] = None
    overnight_reset_hour: Optional[int] = None
    overnight_min_gap_minutes: int = DEFAULT_OVERNIGHT_MIN_GAP_MINUTES
    max_handoff_chars: int = DEFAULT_MAX_HANDOFF_CHARS
    min_messages_to_reset: int = DEFAULT_MIN_MESSAGES_TO_RESET
    stale_process_max_age_hours: float = DEFAULT_STALE_PROCESS_MAX_AGE_HOURS
    check_assistant_question: bool = True
    check_assistant_draft: bool = True
    always_include_search_pointer: bool = False
    open_items_enabled: bool = DEFAULT_OPEN_ITEMS_ENABLED
    open_items_max_items: int = DEFAULT_OPEN_ITEMS_MAX_ITEMS
    open_items_max_item_chars: int = DEFAULT_OPEN_ITEMS_MAX_ITEM_CHARS
    open_items_max_stored_chars: int = DEFAULT_OPEN_ITEMS_MAX_STORED_CHARS
    open_items_max_age_days: float = DEFAULT_OPEN_ITEMS_MAX_AGE_DAYS

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]]) -> "FreshContextConfig":
        """Build a validated config from a raw YAML dict."""
        if not isinstance(raw, Mapping):
            return cls()

        quiet_start: Optional[str] = None
        quiet_end: Optional[str] = None
        quiet_raw: Any = raw.get("quiet_hours")
        if isinstance(quiet_raw, Mapping):
            raw_start: Any = quiet_raw.get("start")
            raw_end: Any = quiet_raw.get("end")
            if parse_hhmm(raw_start) is not None and parse_hhmm(raw_end) is not None:
                quiet_start = str(raw_start).strip()
                quiet_end = str(raw_end).strip()
        else:
            raw_start = raw.get("quiet_hours_start")
            raw_end = raw.get("quiet_hours_end")
            if parse_hhmm(raw_start) is not None and parse_hhmm(raw_end) is not None:
                quiet_start = str(raw_start).strip()
                quiet_end = str(raw_end).strip()

        open_items_raw: Any = raw.get("open_items")
        if isinstance(open_items_raw, (bool, str)):
            open_items_enabled: bool = _coerce_bool(open_items_raw, DEFAULT_OPEN_ITEMS_ENABLED)
            open_items_max_items: int = _coerce_int(
                raw.get("open_items_max_items"), DEFAULT_OPEN_ITEMS_MAX_ITEMS, minimum=1
            )
            open_items_max_item_chars: int = _coerce_int(
                raw.get("open_items_max_item_chars"), DEFAULT_OPEN_ITEMS_MAX_ITEM_CHARS, minimum=20
            )
            open_items_max_stored_chars: int = _coerce_int(
                raw.get("open_items_max_stored_chars"),
                DEFAULT_OPEN_ITEMS_MAX_STORED_CHARS,
                minimum=20,
            )
            open_items_max_age_days: float = _coerce_float(
                raw.get("open_items_max_age_days"), DEFAULT_OPEN_ITEMS_MAX_AGE_DAYS, minimum=0.0
            )
        elif isinstance(open_items_raw, Mapping):
            open_items_enabled = _coerce_bool(
                open_items_raw.get("enabled"), DEFAULT_OPEN_ITEMS_ENABLED
            )
            open_items_max_items = _coerce_int(
                open_items_raw.get("max_items"), DEFAULT_OPEN_ITEMS_MAX_ITEMS, minimum=1
            )
            open_items_max_item_chars = _coerce_int(
                open_items_raw.get("max_item_chars"), DEFAULT_OPEN_ITEMS_MAX_ITEM_CHARS, minimum=20
            )
            open_items_max_stored_chars = _coerce_int(
                open_items_raw.get("max_stored_chars"),
                DEFAULT_OPEN_ITEMS_MAX_STORED_CHARS,
                minimum=20,
            )
            open_items_max_age_days = _coerce_float(
                open_items_raw.get("max_age_days"), DEFAULT_OPEN_ITEMS_MAX_AGE_DAYS, minimum=0.0
            )
        else:
            open_items_enabled = _coerce_bool(
                raw.get("open_items_enabled"), DEFAULT_OPEN_ITEMS_ENABLED
            )
            open_items_max_items = _coerce_int(
                raw.get("open_items_max_items"), DEFAULT_OPEN_ITEMS_MAX_ITEMS, minimum=1
            )
            open_items_max_item_chars = _coerce_int(
                raw.get("open_items_max_item_chars"), DEFAULT_OPEN_ITEMS_MAX_ITEM_CHARS, minimum=20
            )
            open_items_max_stored_chars = _coerce_int(
                raw.get("open_items_max_stored_chars"),
                DEFAULT_OPEN_ITEMS_MAX_STORED_CHARS,
                minimum=20,
            )
            open_items_max_age_days = _coerce_float(
                raw.get("open_items_max_age_days"), DEFAULT_OPEN_ITEMS_MAX_AGE_DAYS, minimum=0.0
            )

        return cls(
            gap_minutes=_coerce_int(raw.get("gap_minutes"), DEFAULT_GAP_MINUTES, minimum=0),
            quiet_hours_start=quiet_start,
            quiet_hours_end=quiet_end,
            overnight_reset_hour=_coerce_optional_hour(raw.get("overnight_reset_hour")),
            overnight_min_gap_minutes=_coerce_int(
                raw.get("overnight_min_gap_minutes"),
                DEFAULT_OVERNIGHT_MIN_GAP_MINUTES,
                minimum=0,
            ),
            max_handoff_chars=_coerce_int(
                raw.get("max_handoff_chars"),
                DEFAULT_MAX_HANDOFF_CHARS,
                minimum=200,
            ),
            min_messages_to_reset=_coerce_int(
                raw.get("min_messages_to_reset"),
                DEFAULT_MIN_MESSAGES_TO_RESET,
                minimum=2,
            ),
            stale_process_max_age_hours=_coerce_float(
                raw.get("stale_process_max_age_hours"),
                DEFAULT_STALE_PROCESS_MAX_AGE_HOURS,
                minimum=0.0,
            ),
            check_assistant_question=_coerce_bool(raw.get("check_assistant_question"), True),
            check_assistant_draft=_coerce_bool(raw.get("check_assistant_draft"), True),
            always_include_search_pointer=_coerce_bool(
                raw.get("always_include_search_pointer"), False
            ),
            open_items_enabled=open_items_enabled,
            open_items_max_items=open_items_max_items,
            open_items_max_item_chars=open_items_max_item_chars,
            open_items_max_stored_chars=open_items_max_stored_chars,
            open_items_max_age_days=open_items_max_age_days,
        )


def load_hermes_config_readonly() -> dict[str, Any]:
    """Read the active Hermes config.yaml without writing state. Fails open to {}."""
    try:
        from hermes_cli.config import load_config_readonly

        loaded: Any = load_config_readonly()
        if isinstance(loaded, dict):
            return loaded
    except Exception as exc:
        logger.debug("Could not read Hermes config.yaml; using defaults: %s", exc)
    return {}


def load_fresh_context_config(raw_config: Optional[Mapping[str, Any]] = None) -> FreshContextConfig:
    """Resolve FreshContextConfig from an explicit mapping or Hermes config.yaml."""
    if raw_config is not None:
        section: Any = raw_config.get("fresh_context")
        if isinstance(section, Mapping):
            return FreshContextConfig.from_mapping(section)
        return FreshContextConfig.from_mapping(raw_config)
    full_cfg: dict[str, Any] = load_hermes_config_readonly()
    section = full_cfg.get("fresh_context")
    if isinstance(section, Mapping):
        return FreshContextConfig.from_mapping(section)
    return FreshContextConfig()
