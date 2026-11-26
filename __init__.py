"""Hermes context engine plugin: fresh working context after an idle break."""

from __future__ import annotations

from typing import Any

from .config import FreshContextConfig, load_fresh_context_config
from .detector import (
    HermesRuntimeStateProbe,
    PendingState,
    ResetDecision,
    RuntimeStateProbe,
    TopicContinuationJudge,
    evaluate_reset,
    is_human_message,
)
from .engine import FreshContextEngine
from .handoff import HandoffItems, build_handoff_text, collect_handoff_items

__all__ = [
    "FreshContextConfig",
    "FreshContextEngine",
    "HandoffItems",
    "HermesRuntimeStateProbe",
    "PendingState",
    "ResetDecision",
    "RuntimeStateProbe",
    "TopicContinuationJudge",
    "build_handoff_text",
    "collect_handoff_items",
    "evaluate_reset",
    "is_human_message",
    "load_fresh_context_config",
    "register",
]


def register(ctx: Any) -> None:
    """Register the fresh-context engine with Hermes."""
    engine: FreshContextEngine = FreshContextEngine()
    ctx.register_context_engine(engine)
