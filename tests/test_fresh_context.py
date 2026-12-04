"""Offline unit tests for hermes-fresh-context against the real Hermes ContextEngine ABC."""

from __future__ import annotations

import importlib.util
import json
import os
import site
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

HERMES_SOURCE_ROOT: Path = Path.home() / ".hermes" / "hermes-agent"
PLUGIN_ROOT: Path = Path(__file__).resolve().parent.parent


def _ensure_hermes_importable() -> None:
    root_str: str = str(HERMES_SOURCE_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    # Read-only lookup of Hermes's committed dependency site-packages so tests
    # can run with HERMES_HOME pointed at a temp directory and zero writes to ~/.hermes.
    try:
        from pm.environments import install_key, site_packages

        key: str = install_key(HERMES_SOURCE_ROOT)
        facts_path: Path = HERMES_SOURCE_ROOT.parent / "installs" / key / "facts.json"
        if facts_path.is_file():
            data: Any = json.loads(facts_path.read_text(encoding="utf-8-sig"))
            env_value: Any = data.get("packages", {}).get("venv", {}).get("environment")
            if isinstance(env_value, str) and env_value:
                sp: Path = site_packages(Path(env_value))
                if sp.is_dir():
                    sp_str: str = str(sp)
                    if sp_str not in sys.path:
                        site.addsitedir(sp_str)
    except Exception:
        pass


def _load_plugin_package() -> types.ModuleType:
    """Import the plugin directory as a package without writing to ~/.hermes."""
    pkg_name: str = "hermes_fresh_context_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(PLUGIN_ROOT / "__init__.py"),
        submodule_search_locations=[str(PLUGIN_ROOT)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not build import spec for plugin package")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


_ensure_hermes_importable()
_PLUGIN = _load_plugin_package()

from agent.context_engine import ContextEngine  # noqa: E402
from agent.conversation_compression_reply_anchor import (  # noqa: E402
    _ensure_compressed_keeps_last_assistant_reply,
)
from agent.turn_context import _should_run_preflight_estimate  # noqa: E402
from session_rules.turns import (  # noqa: E402
    is_compaction_summary_message,
    project_compaction_message_for_display,
    user_originated_turn_view,
)

FreshContextConfig = _PLUGIN.FreshContextConfig
FreshContextEngine = _PLUGIN.FreshContextEngine


class FakeCompressor(ContextEngine):
    """Deterministic in-memory stand-in for ContextCompressor (no network/LLM)."""

    def __init__(self, context_length: int = 200000, threshold_percent: float = 0.50) -> None:
        self.model: str = "fake-model"
        self.context_length: int = context_length
        self.threshold_percent: float = threshold_percent
        self.threshold_tokens: int = int(context_length * threshold_percent)
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_total_tokens: int = 0
        self.compression_count: int = 0
        self.protect_first_n: int = 3
        self.protect_last_n: int = 20
        self.model_thresholds: dict[str, float] = {}
        self.compress_calls: list[dict[str, Any]] = []
        self._last_compression_made_progress: bool = False

    @property
    def name(self) -> str:
        return "compressor"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens", 0))
        self.last_completion_tokens = int(usage.get("completion_tokens", 0))
        self.last_total_tokens = int(usage.get("total_tokens", 0))

    def should_compress(self, prompt_tokens: Optional[int] = None) -> bool:
        tokens: int = self.last_prompt_tokens
        if prompt_tokens is not None:
            tokens = prompt_tokens
        return tokens >= self.threshold_tokens

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
        bypass_cooldown: bool = False,
    ) -> list[dict[str, Any]]:
        self.compress_calls.append(
            {
                "count": len(messages),
                "current_tokens": current_tokens,
                "focus_topic": focus_topic,
                "force": force,
            }
        )
        self.compression_count += 1
        self._last_compression_made_progress = True
        return [
            {
                "role": "user",
                "content": "[CONTEXT SUMMARY]: delegated size summary",
                "_compressed_summary": True,
            },
            dict(messages[-1]),
        ]


@dataclass
class FakeRuntimeProbe:
    """Controllable in-memory runtime probe for pending checks."""

    running_processes: list[dict[str, Any]] = field(default_factory=list)
    active_subagents: list[dict[str, Any]] = field(default_factory=list)
    pending_approval: bool = False
    pending_clarify: bool = False
    raise_on_probe: bool = False

    def list_running_processes(
        self, session_id: str, session_key: str
    ) -> list[dict[str, Any]]:
        if self.raise_on_probe:
            raise RuntimeError("process probe boom")
        return list(self.running_processes)

    def list_active_subagents(self, session_id: str) -> list[dict[str, Any]]:
        if self.raise_on_probe:
            raise RuntimeError("subagent probe boom")
        return list(self.active_subagents)

    def has_pending_approval(self, session_id: str, session_key: str) -> bool:
        if self.raise_on_probe:
            raise RuntimeError("approval probe boom")
        return self.pending_approval

    def has_pending_clarify(self, session_id: str, session_key: str) -> bool:
        if self.raise_on_probe:
            raise RuntimeError("clarify probe boom")
        return self.pending_clarify


class FakeTopicJudge:
    """Stub topic judge exercising the v2 seam."""

    def __init__(self, should_continue: bool = False, raise_error: bool = False) -> None:
        self.should_continue: bool = should_continue
        self.raise_error: bool = raise_error
        self.calls: int = 0

    def should_continue_topic(
        self,
        messages: Sequence[Mapping[str, Any]],
        incoming_message: Mapping[str, Any],
    ) -> bool:
        self.calls += 1
        if self.raise_error:
            raise RuntimeError("topic judge boom")
        return self.should_continue


def _msg(
    role: str,
    content: str,
    *,
    ts: Optional[float] = None,
    display_kind: Optional[str] = None,
    display_metadata: Optional[dict[str, Any]] = None,
    tool_calls: Optional[list[dict[str, Any]]] = None,
    tool_call_id: Optional[str] = None,
    persisted: bool = True,
) -> dict[str, Any]:
    row: dict[str, Any] = {"role": role, "content": content}
    if ts is not None:
        row["timestamp"] = ts
    if display_kind is not None:
        row["display_kind"] = display_kind
    if display_metadata is not None:
        row["display_metadata"] = display_metadata
    if tool_calls is not None:
        row["tool_calls"] = tool_calls
    if tool_call_id is not None:
        row["tool_call_id"] = tool_call_id
    if persisted:
        row["_db_persisted"] = True
    return row


def _make_engine(
    *,
    config: Optional[Any] = None,
    probe: Optional[FakeRuntimeProbe] = None,
    topic_judge: Optional[FakeTopicJudge] = None,
    storage_dir: Optional[Path] = None,
    open_items_store: Optional[Any] = None,
    clock: Optional[Any] = None,
    now: float = 1_700_000_000.0,
) -> tuple[Any, FakeCompressor, FakeRuntimeProbe]:
    cfg = config
    if cfg is None:
        cfg = FreshContextConfig(gap_minutes=180)
    comp = FakeCompressor()
    rt_probe = probe
    if rt_probe is None:
        rt_probe = FakeRuntimeProbe()
    clock_fn = clock
    if clock_fn is None:
        clock_fn = lambda: now
    engine = FreshContextEngine(
        config=cfg,
        compressor=comp,
        runtime_probe=rt_probe,
        topic_judge=topic_judge,
        open_items_store=open_items_store,
        storage_dir=storage_dir,
        clock=clock_fn,
    )
    return engine, comp, rt_probe


class TestFreshContextEngine(unittest.TestCase):
    """Contract and behaviour tests for FreshContextEngine."""

    def test_abc_contract_and_plugin_loader_discovery(self) -> None:
        engine, _, _ = _make_engine()
        self.assertIsInstance(engine, ContextEngine)
        self.assertEqual(engine.name, "fresh-context")

        engine.update_from_response(
            {"prompt_tokens": 12000, "completion_tokens": 300, "total_tokens": 12300}
        )
        self.assertEqual(engine.last_prompt_tokens, 12000)
        status = engine.get_status()
        self.assertEqual(status["last_prompt_tokens"], 12000)
        self.assertEqual(status["gap_minutes"], 180)
        self.assertEqual(status["fresh_context_resets"], 0)

        cloned = engine.clone_for_agent()
        self.assertIsInstance(cloned, FreshContextEngine)
        self.assertIsNot(cloned, engine)
        cloned.update_model("other-model", 64000)
        self.assertEqual(cloned.context_length, 64000)
        self.assertEqual(engine.context_length, 200000)

        # Verify Hermes's own directory plugin heuristic and register(ctx) contract.
        from plugins.context_engine import _is_context_engine_dir

        self.assertTrue(_is_context_engine_dir(PLUGIN_ROOT))

        captured: dict[str, Any] = {}

        class DummyCtx:
            def register_context_engine(self, eng: Any) -> None:
                captured["engine"] = eng

        _PLUGIN.register(DummyCtx())
        self.assertIsInstance(captured["engine"], ContextEngine)
        self.assertEqual(captured["engine"].name, "fresh-context")

    def test_preflight_gate_reaches_engine_on_short_conversations(self) -> None:
        engine, _, _ = _make_engine()
        short_messages = [
            _msg("user", "earlier task", ts=1000.0),
            _msg("assistant", "done with earlier task.", ts=1010.0),
            _msg("user", "new topic", ts=20000.0, persisted=False),
        ]
        self.assertTrue(
            _should_run_preflight_estimate(
                short_messages,
                engine.protect_first_n,
                engine.protect_last_n,
                engine.threshold_tokens,
            )
        )

    def test_gap_not_reached_does_not_reset(self) -> None:
        t0: float = 1_700_000_000.0
        engine, comp, _ = _make_engine(now=t0 + 60 * 60)
        messages = [
            _msg("user", "Check the build status.", ts=t0),
            _msg("assistant", "The build passed with zero errors.", ts=t0 + 15),
            _msg("user", "Great, now check staging.", ts=t0 + 60 * 60, persisted=False),
        ]

        self.assertFalse(engine.should_compress_preflight(messages))
        self.assertIsNotNone(engine._last_decision)
        self.assertEqual(engine._last_decision.reason, "gap_not_reached")
        out = engine.compress(messages)
        self.assertEqual(len(comp.compress_calls), 1)
        self.assertEqual(out[0]["content"], "[CONTEXT SUMMARY]: delegated size summary")

    def test_gap_reached_nothing_pending_resets_with_empty_handoff(self) -> None:
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 4 * 3600
        engine, comp, _ = _make_engine(now=t_next)
        messages = [
            _msg("user", "Summarize yesterday's deploy logs in detail.", ts=t0),
            _msg("assistant", "All 12 services deployed cleanly with zero errors.", ts=t0 + 30),
            _msg("user", "What is the weather in Ljubljana today?", ts=t_next, persisted=False),
        ]

        self.assertTrue(engine.should_compress_preflight(messages))
        result = engine.compress(messages)
        self.assertEqual(len(comp.compress_calls), 0)
        self.assertEqual(engine.fresh_context_resets, 1)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["role"], "assistant")
        self.assertEqual(result[0]["content"], "All 12 services deployed cleanly with zero errors.")
        self.assertEqual(result[0]["timestamp"], t0 + 30)
        self.assertTrue(result[0].get("_compaction_tail"))
        self.assertNotIn("_db_persisted", result[0])
        self.assertEqual(result[1]["role"], "user")
        self.assertEqual(result[1]["content"], "What is the weather in Ljubljana today?")
        self.assertTrue(result[1].get("_compaction_tail"))
        self.assertNotIn("_db_persisted", result[1])

    def test_gap_reached_with_open_items_emits_short_hidden_handoff(self) -> None:
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 5 * 3600
        probe = FakeRuntimeProbe(
            running_processes=[
                {
                    "session_id": "proc_dev_srv",
                    "command": "npm run dev",
                    "status": "running",
                    "uptime_seconds": 30 * 3600,
                }
            ]
        )
        engine, comp, _ = _make_engine(probe=probe, now=t_next)
        messages = [
            _msg(
                "user",
                "Work on the release notes for v2.4, summarize all five sections of the changelog, "
                "and keep the local preview server running while we review the layout.",
                ts=t0,
            ),
            _msg(
                "assistant",
                "I went through the git history, grouped the changes into highlights, breaking "
                "changes, bug fixes, performance notes, and migration steps, and saved the notes "
                "to /tmp/release-draft.md.\n- [ ] Decide launch date",
                ts=t0 + 20,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "todo",
                            "arguments": '{"todos": [{"id": "1", "content": "Confirm changelog sign-off", "status": "pending"}]}',
                        },
                    }
                ],
            ),
            _msg("tool", '{"ok": true, "saved": 1}', ts=t0 + 21, tool_call_id="call_1"),
            _msg(
                "assistant",
                "The release notes file is written and verified at /tmp/release-draft.md with "
                "every section formatted for the website build.",
                ts=t0 + 30,
            ),
            _msg("user", "Switch gears: check my calendar for today.", ts=t_next, persisted=False),
        ]

        self.assertTrue(engine.should_compress_preflight(messages))
        result = engine.compress(messages)
        self.assertEqual(len(comp.compress_calls), 0)
        self.assertEqual(len(result), 3)

        handoff = result[0]
        self.assertEqual(handoff["role"], "user")
        self.assertTrue(handoff["_compressed_summary"])
        self.assertEqual(handoff["display_kind"], "hidden")
        self.assertIn("Open drafts:", handoff["content"])
        self.assertIn("/tmp/release-draft.md", handoff["content"])
        self.assertIn("Pending decisions:", handoff["content"])
        self.assertIn("Running jobs:", handoff["content"])
        self.assertIn("proc_dev_srv", handoff["content"])
        self.assertIn("session_search", handoff["content"])

        self.assertTrue(is_compaction_summary_message(handoff))
        self.assertIsNone(project_compaction_message_for_display(handoff))
        self.assertIsNone(user_originated_turn_view(handoff))
        self.assertEqual(result[1]["role"], "assistant")
        self.assertTrue(result[1].get("_compaction_tail"))
        self.assertEqual(result[2]["content"], "Switch gears: check my calendar for today.")
        self.assertTrue(result[2].get("_compaction_tail"))

    def test_gap_reached_blocked_by_pending_runtime_and_transcript_signals(self) -> None:
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 4 * 3600

        base_msgs = [
            _msg("user", "Run the full migration.", ts=t0),
            _msg("assistant", "Migration started in the background.", ts=t0 + 20),
            _msg("user", "Any update on dinner?", ts=t_next, persisted=False),
        ]

        # 1. Running background process blocks reset.
        proc_probe = FakeRuntimeProbe(
            running_processes=[
                {
                    "session_id": "proc_42",
                    "command": "python migrate.py",
                    "status": "running",
                    "uptime_seconds": 600,
                }
            ]
        )
        eng, _, _ = _make_engine(probe=proc_probe, now=t_next)
        self.assertFalse(eng.should_compress_preflight(base_msgs))
        self.assertIn("running_process:proc_42", eng._last_decision.pending.reasons)

        # 2. Active delegated subagent blocks reset.
        sub_probe = FakeRuntimeProbe(
            active_subagents=[{"subagent_id": "sub_7", "goal": "audit repo", "status": "running"}]
        )
        eng, _, _ = _make_engine(probe=sub_probe, now=t_next)
        self.assertFalse(eng.should_compress_preflight(base_msgs))
        self.assertIn("active_subagent:sub_7", eng._last_decision.pending.reasons)

        # 3. Pending approval prompt blocks reset.
        appr_probe = FakeRuntimeProbe(pending_approval=True)
        eng, _, _ = _make_engine(probe=appr_probe, now=t_next)
        self.assertFalse(eng.should_compress_preflight(base_msgs))
        self.assertIn("pending_approval", eng._last_decision.pending.reasons)

        # 4. Pending clarify prompt blocks reset.
        clarify_probe = FakeRuntimeProbe(pending_clarify=True)
        eng, _, _ = _make_engine(probe=clarify_probe, now=t_next)
        self.assertFalse(eng.should_compress_preflight(base_msgs))
        self.assertIn("pending_clarify", eng._last_decision.pending.reasons)

        # 5. Unanswered assistant question blocks reset.
        question_msgs = [
            _msg("user", "Draft an email to Alex.", ts=t0),
            _msg("assistant", "Should I include the Q3 numbers or keep it brief?", ts=t0 + 15),
            _msg("user", "Keep it brief.", ts=t_next, persisted=False),
        ]
        eng, _, _ = _make_engine(now=t_next)
        self.assertFalse(eng.should_compress_preflight(question_msgs))
        self.assertIn("unanswered_assistant_question", eng._last_decision.pending.reasons)

        # 6. Unapproved draft in assistant reply blocks reset.
        draft_msgs = [
            _msg("user", "Write a reply to Sam.", ts=t0),
            _msg("assistant", "Draft: Hi Sam, thanks for the update. Let's meet Tuesday.", ts=t0 + 15),
            _msg("user", "Looks good, send it.", ts=t_next, persisted=False),
        ]
        eng, _, _ = _make_engine(now=t_next)
        self.assertFalse(eng.should_compress_preflight(draft_msgs))
        self.assertIn("unapproved_draft", eng._last_decision.pending.reasons)

        # 7. Unanswered tool call blocks reset.
        tool_msgs = [
            _msg("user", "Inspect logs.", ts=t0),
            _msg(
                "assistant",
                "",
                ts=t0 + 10,
                tool_calls=[
                    {
                        "id": "call_99",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": "{}"},
                    }
                ],
            ),
            _msg("user", "Still there?", ts=t_next, persisted=False),
        ]
        eng, _, _ = _make_engine(now=t_next)
        self.assertFalse(eng.should_compress_preflight(tool_msgs))
        self.assertIn("unanswered_tool_calls", eng._last_decision.pending.reasons)

    def test_non_human_messages_in_gap_do_not_count_as_activity(self) -> None:
        t0: float = 1_700_000_000.0
        t_cron: float = t0 + 3 * 3600
        t_proc: float = t0 + 3 * 3600 + 600
        t_bot: float = t0 + 3 * 3600 + 1200
        t_human_return: float = t0 + 4 * 3600

        engine, _, _ = _make_engine(now=t_human_return)
        messages = [
            _msg("user", "Finish the report summary for Friday.", ts=t0),
            _msg("assistant", "Report summary is complete and saved.", ts=t0 + 30),
            _msg(
                "user",
                '[Cronjob "Morning inbox" output — scheduled job, not the user. Review it.]\n\nNo urgent mail.',
                ts=t_cron,
                display_kind="internal_notification",
            ),
            _msg("assistant", "Noted, inbox is clear.", ts=t_cron + 10),
            _msg(
                "user",
                "[IMPORTANT: Background process proc_1 finished with exit code 0.]",
                ts=t_proc,
                display_kind="process_complete",
            ),
            _msg("assistant", "Background backup completed.", ts=t_proc + 10),
            _msg(
                "user",
                "Message from 🤖 Scribe (@scribe): Synced notes.",
                ts=t_bot,
                display_kind="internal_notification",
            ),
            _msg("assistant", "Thanks, noted.", ts=t_bot + 10),
            _msg("user", "Good morning, what is on my schedule?", ts=t_human_return, persisted=False),
        ]

        self.assertTrue(engine.should_compress_preflight(messages))
        self.assertEqual(engine._last_decision.previous_human_index, 0)
        self.assertAlmostEqual(engine._last_decision.gap_seconds, 4 * 3600)

        # Non-human incoming message never triggers a fresh-context reset.
        cron_incoming = messages[:-1]
        self.assertFalse(engine.should_compress_preflight(cron_incoming))
        self.assertEqual(engine._last_decision.reason, "incoming_not_human")

    def test_unanswered_human_question_still_blocks_after_cron_noise_in_gap(self) -> None:
        t0: float = 1_700_000_000.0
        t_cron: float = t0 + 2 * 3600
        t_return: float = t0 + 4 * 3600

        engine, _, _ = _make_engine(now=t_return)
        messages = [
            _msg("user", "Prepare the invoice email.", ts=t0),
            _msg("assistant", "Invoice email is ready. Shall I send it now?", ts=t0 + 20),
            _msg(
                "user",
                '[Cronjob "Nightly check" output — scheduled job, not the user.]\n\nAll green.',
                ts=t_cron,
                display_kind="internal_notification",
            ),
            _msg("assistant", "Nightly check passed.", ts=t_cron + 10),
            _msg("user", "Yes, go ahead.", ts=t_return, persisted=False),
        ]

        self.assertFalse(engine.should_compress_preflight(messages))
        self.assertIn("unanswered_assistant_question", engine._last_decision.pending.reasons)

    def test_overnight_boundary_and_topic_seam(self) -> None:
        t_night: float = datetime(2026, 11, 26, 23, 0, tzinfo=timezone.utc).timestamp()
        t_morning: float = datetime(2026, 11, 27, 5, 0, tzinfo=timezone.utc).timestamp()
        cfg = FreshContextConfig(
            gap_minutes=600,
            overnight_reset_hour=4,
            overnight_min_gap_minutes=30,
        )
        decision = _PLUGIN.evaluate_reset(
            [
                _msg("user", "Wrapped up for tonight.", ts=t_night),
                _msg("assistant", "Good night, everything is saved.", ts=t_night + 10),
                _msg("user", "Morning!", ts=t_morning, persisted=False),
            ],
            config=cfg,
            now_ts=t_morning,
            tz_factory=lambda ts: datetime.fromtimestamp(ts, tz=timezone.utc),
        )
        self.assertTrue(decision.should_reset)
        self.assertEqual(decision.reason, "overnight_boundary_crossed")

        judge = FakeTopicJudge(should_continue=True)
        engine, _, _ = _make_engine(topic_judge=judge, now=t_morning)
        messages = [
            _msg("user", "Check issue 42.", ts=t_night),
            _msg("assistant", "Issue 42 is a timeout in worker.py.", ts=t_night + 15),
            _msg("user", "What about line 88 of worker.py?", ts=t_morning, persisted=False),
        ]
        self.assertFalse(engine.should_compress_preflight(messages))
        self.assertEqual(judge.calls, 1)
        self.assertEqual(engine._last_decision.reason, "topic_continuation_veto")

    def test_manual_force_and_focus_compress_delegate_to_builtin_compressor(self) -> None:
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 5 * 3600
        engine, comp, _ = _make_engine(now=t_next)
        messages = [
            _msg("user", "Old topic.", ts=t0),
            _msg("assistant", "Old answer.", ts=t0 + 10),
            _msg("user", "New topic.", ts=t_next, persisted=False),
        ]

        result = engine.compress(messages, force=True, focus_topic="database schema")
        self.assertEqual(len(comp.compress_calls), 1)
        self.assertTrue(comp.compress_calls[0]["force"])
        self.assertEqual(comp.compress_calls[0]["focus_topic"], "database schema")
        self.assertEqual(result[0]["content"], "[CONTEXT SUMMARY]: delegated size summary")

    def test_fail_open_on_internal_exception(self) -> None:
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 5 * 3600
        broken_probe = FakeRuntimeProbe(raise_on_probe=True)
        engine, _, _ = _make_engine(probe=broken_probe, now=t_next)
        messages = [
            _msg("user", "First turn.", ts=t0),
            _msg("assistant", "First reply.", ts=t0 + 10),
            _msg("user", "Second turn after break.", ts=t_next, persisted=False),
        ]

        self.assertFalse(engine.should_compress_preflight(messages))
        out = engine.compress(messages)
        self.assertIs(out, messages)

        bad_judge = FakeTopicJudge(raise_error=True)
        engine2, _, _ = _make_engine(topic_judge=bad_judge, now=t_next)
        self.assertFalse(engine2.should_compress_preflight(messages))
        out2 = engine2.compress(messages)
        self.assertIs(out2, messages)

    def test_hermes_reply_anchor_behavior_on_empty_handoff(self) -> None:
        """Verify plugin carries the last reply so host #118900 does not re-insert a duplicate."""
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 4 * 3600
        engine, _, _ = _make_engine(now=t_next)
        messages = [
            _msg("user", "Explain the whole architecture in detail. " * 20, ts=t0),
            _msg("assistant", "Here is the summary of the architecture.", ts=t0 + 20),
            _msg("user", "New unrelated question.", ts=t_next, persisted=False),
        ]
        compressed = engine.compress(messages)
        self.assertEqual(len(compressed), 2)
        self.assertEqual(compressed[0]["role"], "assistant")
        self.assertEqual(compressed[0]["content"], "Here is the summary of the architecture.")
        self.assertTrue(compressed[0].get("_compaction_tail"))
        self.assertEqual(compressed[1]["content"], "New unrelated question.")
        self.assertTrue(compressed[1].get("_compaction_tail"))

        reinserted = _ensure_compressed_keeps_last_assistant_reply(messages, compressed)
        self.assertIsNone(reinserted)
        self.assertEqual(len(compressed), 2)

    def test_carried_reply_prevents_display_duplicate_and_restores_timestamp(self) -> None:
        """Verify carried reply restores missing timestamp from persistence and yields 1 DISPLAY row."""
        from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
        from persistence.conversation.sessions import NewSession
        from persistence_assembly import open_persistence, profile_scope

        t0: float = 1_700_000_000.0
        t_reply: float = t0 + 20.0
        t_next: float = t0 + 4 * 3600.0
        sid: str = "test-display-dedupe-session"

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-display-") as tmp_dir:
            store = open_persistence(profile_scope(home=Path(tmp_dir)), eager=True)
            try:
                store.sessions.create(NewSession(session_id=sid, source="local", model="test-model"))
                store.messages.append(
                    sid,
                    NewMessage(
                        role="user",
                        content="Earlier long task to archive.",
                        timestamp=t0,
                        message_uid="uid-u1",
                    ),
                )
                store.messages.append(
                    sid,
                    NewMessage(
                        role="assistant",
                        content="Earlier task is complete.",
                        timestamp=t_reply,
                        message_uid="uid-a1",
                    ),
                )

                # Simulate gateway/session_transcript.py resume load (no _row_id, no timestamp).
                resumed: list[dict[str, Any]] = [
                    m.as_openai_message()
                    for m in store.messages.read_conversation(
                        sid, ConversationRequest(repair_alternation=True)
                    )
                ]
                for row in resumed:
                    row["_db_persisted"] = True
                resumed.append({"role": "user", "content": "New topic after break."})

                engine, _, _ = _make_engine(now=t_next)
                engine.bind_session_state(session_id=sid, persistence=store)
                self.assertTrue(engine.should_compress_preflight(resumed))
                compressed: list[dict[str, Any]] = engine.compress(resumed)

                self.assertEqual(len(compressed), 2)
                self.assertEqual(compressed[0]["role"], "assistant")
                self.assertEqual(compressed[0]["timestamp"], t_reply)
                self.assertTrue(compressed[0].get("_compaction_tail"))
                self.assertTrue(compressed[1].get("_compaction_tail"))
                self.assertIsNone(
                    _ensure_compressed_keeps_last_assistant_reply(resumed, compressed)
                )

                # Mirror _commit_compaction: pop _compaction_tail, subtract 1 unpersisted user row.
                tail_tagged: int = sum(
                    1 for m in compressed if isinstance(m, dict) and m.pop("_compaction_tail", None)
                )
                self.assertEqual(tail_tagged, 2)
                durable_tail_count: int = tail_tagged - 1
                store.messages.compact(
                    sid,
                    [NewMessage.from_live(m) for m in compressed],
                    carried_tail_count=durable_tail_count,
                )

                display_rows = store.messages.read_conversation(
                    sid,
                    ConversationRequest(
                        view=TranscriptView.DISPLAY,
                        include_lineage=True,
                        include_row_ids=True,
                    ),
                )
                assistant_texts: list[str] = [
                    str(r.content) for r in display_rows if r.role == "assistant"
                ]
                self.assertEqual(assistant_texts, ["Earlier task is complete."])
                assistant_rows = [r for r in display_rows if r.role == "assistant"]
                self.assertAlmostEqual(float(assistant_rows[0].timestamp), t_reply)
            finally:
                store.close()

        # Non-adjacent reply (intervening internal notification): keep timestamp, skip _compaction_tail.
        non_adj_engine, _, _ = _make_engine(now=t_next)
        non_adj_messages = [
            _msg("user", "Earlier prompt.", ts=t0),
            _msg("assistant", "Earlier reply.", ts=t_reply),
            _msg(
                "user",
                "[IMPORTANT: Background process proc_1 finished with exit code 0.]",
                ts=t0 + 1800,
                display_kind="process_complete",
            ),
            _msg("user", "Fresh prompt after break.", ts=t_next, persisted=False),
        ]
        non_adj_out = non_adj_engine.compress(non_adj_messages)
        self.assertEqual(len(non_adj_out), 2)
        self.assertEqual(non_adj_out[0]["content"], "Earlier reply.")
        self.assertEqual(non_adj_out[0]["timestamp"], t_reply)
        self.assertNotIn("_compaction_tail", non_adj_out[0])
        self.assertNotIn("_compaction_tail", non_adj_out[1])

    def test_real_context_compressor_wrapping(self) -> None:
        """Verify FreshContextEngine wraps the real ContextCompressor without LLM calls."""
        from agent.context_compressor import ContextCompressor

        t0: float = 1_700_000_000.0
        t_next: float = t0 + 4 * 3600
        real_comp = ContextCompressor(
            model="test-model",
            quiet_mode=True,
            config_context_length=200000,
        )
        probe = FakeRuntimeProbe()
        engine = FreshContextEngine(
            config=FreshContextConfig(gap_minutes=180),
            compressor=real_comp,
            runtime_probe=probe,
            clock=lambda: t_next,
        )
        self.assertIsInstance(engine, ContextEngine)
        self.assertEqual(engine.protect_first_n, 0)
        self.assertEqual(engine.protect_last_n, 0)
        self.assertEqual(engine.threshold_tokens, real_comp.threshold_tokens)

        messages = [
            _msg("user", "Old message from earlier today.", ts=t0),
            _msg("assistant", "Old reply from earlier today.", ts=t0 + 15),
            _msg("user", "Fresh question after 4 hours.", ts=t_next, persisted=False),
        ]
        self.assertTrue(engine.should_compress_preflight(messages))
        out = engine.compress(messages)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["content"], "Old reply from earlier today.")
        self.assertTrue(out[0].get("_compaction_tail"))
        self.assertEqual(out[1]["content"], "Fresh question after 4 hours.")
        self.assertTrue(out[1].get("_compaction_tail"))
        self.assertEqual(engine.fresh_context_resets, 1)
        self.assertEqual(engine.compression_count, 0)

        cloned = engine.clone_for_agent()
        self.assertIsInstance(cloned, FreshContextEngine)
        self.assertIsNot(cloned, engine)
        cloned.update_model("other-model", 128000)
        self.assertEqual(cloned.context_length, 128000)
        self.assertEqual(engine.context_length, 200000)

    def test_forwards_compressor_state_read_by_cache_edge_gate(self) -> None:
        """Verify the edge gate and turn preflight see the wrapped compressor's state."""
        from agent.context_compressor import ContextCompressor
        from agent.prompt_cache_lifecycle import edge

        real_comp = ContextCompressor(
            model="test-model",
            quiet_mode=True,
            config_context_length=200000,
        )
        engine = FreshContextEngine(
            config=FreshContextConfig(gap_minutes=60),
            compressor=real_comp,
            runtime_probe=FakeRuntimeProbe(),
            clock=lambda: 1_700_000_000.0,
        )
        agent = types.SimpleNamespace(context_compressor=engine, _session_messages=[])

        self.assertIs(engine.awaiting_real_usage_after_compression, False)
        self.assertEqual(engine.last_compression_rough_tokens, 0)
        self.assertEqual(engine.summary_target_ratio, real_comp.summary_target_ratio)
        self.assertEqual(engine.tail_mode, real_comp.tail_mode)
        self.assertEqual(engine.tail_token_budget, real_comp.tail_token_budget)
        summary_msg = {
            "role": "user",
            "content": "[CONTEXT COMPACTION — REFERENCE ONLY] earlier turns",
            "_compressed_summary": True,
        }
        self.assertTrue(engine._is_context_summary_message(summary_msg))
        self.assertFalse(engine._is_context_summary_message({"role": "user", "content": "hi"}))
        self.assertIsNone(edge._compressor_blocked(agent))

        # Hermes assigns these on agent.context_compressor after a compaction commit
        # (agent/conversation_compression.py); they must land on the wrapped compressor.
        engine.awaiting_real_usage_after_compression = True
        engine.last_compression_rough_tokens = 23000
        self.assertIs(real_comp.awaiting_real_usage_after_compression, True)
        self.assertEqual(real_comp.last_compression_rough_tokens, 23000)
        self.assertNotIn("awaiting_real_usage_after_compression", vars(engine))
        self.assertEqual(edge._compressor_blocked(agent), "awaiting_usage")
        self.assertEqual(edge._compaction_baseline(agent), 23000)

        # The next real usage clears the flag through the wrapped compressor.
        engine.update_from_response(
            {"prompt_tokens": 30000, "completion_tokens": 100, "total_tokens": 30100}
        )
        self.assertIs(engine.awaiting_real_usage_after_compression, False)
        self.assertIsNone(edge._compressor_blocked(agent))

        # Hermes writes these from config reloads and the auxiliary-context clamp.
        engine.summary_target_ratio = 0.3
        engine.tail_mode = "legacy"
        engine.tail_token_budget = 12345
        self.assertEqual(real_comp.summary_target_ratio, 0.3)
        self.assertEqual(real_comp.tail_mode, "legacy")
        self.assertEqual(real_comp.tail_token_budget, 12345)

        # The summary-failure cooldown is not forwarded: Hermes's turn-start preflight would
        # otherwise skip should_compress_preflight(), and the idle reset makes no summary call.
        real_comp._summary_failure_cooldown_until = float("inf")
        self.assertIsNotNone(real_comp.get_active_compression_failure_cooldown())
        self.assertIsNone(
            getattr(engine, "get_active_compression_failure_cooldown", lambda: None)()
        )
        self.assertIsNone(edge._compressor_blocked(agent))
        messages = [
            _msg("user", "Old message.", ts=1_700_000_000.0 - 2 * 3600),
            _msg("assistant", "Old reply.", ts=1_700_000_000.0 - 2 * 3600 + 15),
            _msg("user", "New question.", ts=1_700_000_000.0, persisted=False),
        ]
        self.assertTrue(engine.should_compress_preflight(messages))

        # A compressor without these attributes keeps Hermes's getattr defaults.
        bare_engine, _, _ = _make_engine()
        bare_agent = types.SimpleNamespace(context_compressor=bare_engine, _session_messages=[])
        self.assertIs(getattr(bare_engine, "awaiting_real_usage_after_compression", False), False)
        self.assertEqual(getattr(bare_engine, "last_compression_rough_tokens", 0), 0)
        self.assertIsNone(getattr(bare_engine, "get_active_compression_failure_cooldown", None))
        self.assertIsNone(edge._compressor_blocked(bare_agent))
        self.assertEqual(edge._compaction_baseline(bare_agent), 0)

    def test_unforced_compress_on_transcript_ending_with_unanswered_human_message(self) -> None:
        """compress() as the Hermes cache-edge compaction calls it (force=False, no focus) when the last message is an unanswered human turn."""
        t0: float = 1_700_000_000.0
        t_human: float = t0 + 2 * 3600
        t_edge: float = t_human + 20 * 60
        config = FreshContextConfig(gap_minutes=60)

        # The gap is measured between the two human messages, not to the edge time, so the
        # result is the reset the human turn's own preflight would have made.
        engine, comp, _ = _make_engine(config=config, now=t_edge)
        messages = [
            _msg("system", "System prompt."),
            _msg("user", "Check the build status.", ts=t0),
            _msg("assistant", "The build passed.", ts=t0 + 15),
            _msg("user", "Now deploy staging.", ts=t_human),
        ]
        out = engine.compress(messages)
        self.assertEqual(comp.compress_calls, [])
        self.assertEqual(engine.fresh_context_resets, 1)
        self.assertEqual(engine._last_decision.gap_seconds, 2 * 3600)
        self.assertEqual(out[0]["role"], "system")
        self.assertEqual(out[-2]["content"], "The build passed.")
        self.assertEqual(out[-1]["content"], "Now deploy staging.")
        self.assertEqual(out[-1]["timestamp"], t_human)
        self.assertNotIn("_db_persisted", out[-1])

        # A second edge compaction on the already reset transcript has no earlier human
        # message, so it delegates to the stock compressor instead of resetting again.
        out_again = engine.compress(out)
        self.assertEqual(engine._last_decision.reason, "no_previous_human_message")
        self.assertEqual(engine.fresh_context_resets, 1)
        self.assertEqual(len(comp.compress_calls), 1)
        self.assertEqual(out_again[0]["content"], "[CONTEXT SUMMARY]: delegated size summary")

        # Human messages closer than the gap: the edge time does not count, so it delegates.
        engine2, comp2, _ = _make_engine(config=config, now=t0 + 6 * 3600)
        close_messages = [
            _msg("user", "Check the build status.", ts=t0),
            _msg("assistant", "The build passed.", ts=t0 + 15),
            _msg("user", "Now deploy staging.", ts=t0 + 30 * 60),
        ]
        engine2.compress(close_messages)
        self.assertEqual(engine2._last_decision.reason, "gap_not_reached")
        self.assertEqual(engine2.fresh_context_resets, 0)
        self.assertEqual(len(comp2.compress_calls), 1)

        # Pending state still blocks the reset at the edge.
        busy_probe = FakeRuntimeProbe(
            running_processes=[{"id": "p1", "command": "make deploy"}]
        )
        engine3, comp3, _ = _make_engine(config=config, probe=busy_probe, now=t_edge)
        engine3.compress(messages)
        self.assertEqual(engine3._last_decision.reason, "pending_state_blocks_reset")
        self.assertEqual(engine3.fresh_context_resets, 0)
        self.assertEqual(len(comp3.compress_calls), 1)

    def test_hermes_plugin_loader_loads_plugin_directory(self) -> None:
        """Verify Hermes's real context_engine loader recognizes and loads this plugin dir."""
        from plugins import context_engine as ce_loader

        self.assertTrue(ce_loader._is_context_engine_dir(PLUGIN_ROOT))
        old_hermes_home: Optional[str] = os.environ.get("HERMES_HOME")
        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-loader-") as tmp_dir:
            os.environ["HERMES_HOME"] = tmp_dir
            try:
                loaded = ce_loader._load_engine_from_dir(PLUGIN_ROOT)
            finally:
                if old_hermes_home is None:
                    os.environ.pop("HERMES_HOME", None)
                else:
                    os.environ["HERMES_HOME"] = old_hermes_home
        self.assertIsNotNone(loaded)
        self.assertIsInstance(loaded, ContextEngine)
        self.assertEqual(loaded.name, "fresh-context")

    def test_has_content_to_compress_delegates_and_fails_open(self) -> None:
        """Verify manual /compress preflight guard delegates to the wrapped compressor."""
        engine, comp, _ = _make_engine(now=1_700_000_000.0)
        messages = [
            _msg("user", "Short message.", ts=1_700_000_000.0),
            _msg("assistant", "Short reply.", ts=1_700_000_005.0),
        ]

        comp.has_content_to_compress = lambda msgs: False  # type: ignore[method-assign]
        self.assertFalse(engine.has_content_to_compress(messages))

        comp.has_content_to_compress = lambda msgs: True  # type: ignore[method-assign]
        self.assertTrue(engine.has_content_to_compress(messages))

        def _boom(_msgs: Any) -> bool:
            raise RuntimeError("guard failure")

        comp.has_content_to_compress = _boom  # type: ignore[method-assign]
        self.assertTrue(engine.has_content_to_compress(messages))

    def test_runtime_probe_passes_both_task_id_and_session_key(self) -> None:
        """Verify HermesRuntimeStateProbe queries process_registry by both task_id and session_key."""
        from tools import process_registry as pr_mod

        calls: list[tuple[Optional[str], Optional[str]]] = []
        orig_list = pr_mod.process_registry.list_sessions

        def _fake_list_sessions(
            task_id: Optional[str] = None,
            session_key: Optional[str] = None,
            *,
            include_retained: bool = False,
        ) -> list[dict[str, Any]]:
            calls.append((task_id, session_key))
            return [
                {"session_id": "proc_live", "command": "sleep 180", "status": "running"},
                {"session_id": "proc_done", "command": "echo hi", "status": "exited"},
            ]

        pr_mod.process_registry.list_sessions = _fake_list_sessions  # type: ignore[method-assign]
        try:
            probe = _PLUGIN.HermesRuntimeStateProbe()
            found = probe.list_running_processes(
                "local-abc123",
                "agent:main:local:dm:local-abc123",
            )
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["session_id"], "proc_live")
            self.assertEqual(calls[-1], ("local-abc123", "agent:main:local:dm:local-abc123"))

            found_cli = probe.list_running_processes("local-cli-only", "")
            self.assertEqual(len(found_cli), 1)
            self.assertEqual(calls[-1], ("local-cli-only", "local-cli-only"))
        finally:
            pr_mod.process_registry.list_sessions = orig_list  # type: ignore[method-assign]

    def test_open_items_add_list_resolve_and_conversation_isolation(self) -> None:
        """Verify open_items tool schema, add/list/resolve, renewal, and per-conversation isolation."""
        t_box: list[float] = [1_700_000_000.0]

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-oi-") as tmp_dir:
            storage = Path(tmp_dir)
            engine, _, _ = _make_engine(storage_dir=storage, clock=lambda: t_box[0])
            engine.on_session_start("sid-1", conversation_id="agent:main:local:dm:conv-1")

            schemas_a = engine.get_tool_schemas()
            schemas_b = engine.get_tool_schemas()
            self.assertEqual(len(schemas_a), 1)
            self.assertEqual(schemas_a, schemas_b)
            self.assertEqual(schemas_a[0]["name"], "open_items")
            desc = schemas_a[0]["description"].lower()
            self.assertIn("decision", desc)
            self.assertIn("draft", desc)
            self.assertIn("promised", desc)
            self.assertIn("memory", desc)
            self.assertIn("resolve", desc)
            self.assertIn("full text", desc)
            self.assertIn("shortened", desc)
            self.assertIn("200 characters", desc)
            self.assertIn("4000 characters", desc)
            self.assertIn("200 characters", schemas_a[0]["parameters"]["properties"]["text"]["description"])
            self.assertIn("4000 characters", schemas_a[0]["parameters"]["properties"]["text"]["description"])

            custom_engine, _, _ = _make_engine(
                config=FreshContextConfig(
                    open_items_max_item_chars=120,
                    open_items_max_stored_chars=2500,
                ),
                storage_dir=storage,
                clock=lambda: t_box[0],
            )
            custom_a = custom_engine.get_tool_schemas()
            custom_b = custom_engine.get_tool_schemas()
            self.assertEqual(json.dumps(custom_a, sort_keys=True), json.dumps(custom_b, sort_keys=True))
            self.assertIn("120 characters", custom_a[0]["description"])
            self.assertIn("2500 characters", custom_a[0]["description"])
            self.assertIn("120 characters", custom_a[0]["parameters"]["properties"]["text"]["description"])
            self.assertIn("2500 characters", custom_a[0]["parameters"]["properties"]["text"]["description"])

            listed_empty = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertTrue(listed_empty["ok"])
            self.assertEqual(listed_empty["items"], [])
            self.assertEqual(listed_empty["count"], 0)

            added_1 = json.loads(
                engine.handle_tool_call(
                    "open_items",
                    {"action": "add", "text": "  Decided   to ship v0.2 on Friday  "},
                )
            )
            self.assertTrue(added_1["ok"])
            self.assertFalse(added_1["renewed"])
            self.assertFalse(added_1["truncated"])
            self.assertEqual(added_1["item"]["id"], "1")
            self.assertEqual(added_1["item"]["text"], "Decided to ship v0.2 on Friday")

            added_2 = json.loads(
                engine.handle_tool_call(
                    "open_items",
                    {"action": "add", "text": "Draft reply to vendor waiting for approval"},
                )
            )
            self.assertTrue(added_2["ok"])
            self.assertEqual(added_2["item"]["id"], "2")
            self.assertEqual(added_2["count"], 2)

            # Re-adding identical text (case/whitespace-insensitive) renews instead of duplicating.
            t_box[0] += 3600.0
            renewed = json.loads(
                engine.handle_tool_call(
                    "open_items",
                    {"action": "add", "text": "decided to ship v0.2 on friday"},
                )
            )
            self.assertTrue(renewed["ok"])
            self.assertTrue(renewed["renewed"])
            self.assertEqual(renewed["item"]["id"], "1")
            self.assertEqual(renewed["count"], 2)
            self.assertGreater(renewed["item"]["updated_at"], renewed["item"]["created_at"])

            # A cloned agent on another conversation sees an isolated list.
            other_engine = engine.clone_for_agent()
            other_engine.on_session_start("sid-2", conversation_id="agent:main:local:dm:conv-2")
            other_list = json.loads(other_engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertTrue(other_list["ok"])
            self.assertEqual(other_list["items"], [])

            # Resolve by '[#1]' handoff token and by exact text fallback.
            res_1 = json.loads(
                engine.handle_tool_call("open_items", {"action": "resolve", "id": "[#1]"})
            )
            self.assertTrue(res_1["ok"])
            self.assertEqual(res_1["resolved"]["id"], "1")
            self.assertEqual(res_1["remaining"], 1)

            # Reusing the same engine across on_session_reset() to a new CLI session clears stale conversation_id.
            engine.on_session_reset()
            engine.on_session_start("sid-cli-fresh")
            cli_list = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertTrue(cli_list["ok"])
            self.assertEqual(cli_list["items"], [])

            # Re-bind back to conv-1 and finish resolving item 2 by exact text fallback.
            engine.on_session_start("sid-1", conversation_id="agent:main:local:dm:conv-1")
            res_2 = json.loads(
                engine.handle_tool_call(
                    "open_items",
                    {"action": "resolve", "text": "draft reply to vendor waiting for approval"},
                )
            )
            self.assertTrue(res_2["ok"])
            self.assertEqual(res_2["resolved"]["id"], "2")
            self.assertEqual(res_2["remaining"], 0)

            res_missing = json.loads(
                engine.handle_tool_call("open_items", {"action": "resolve", "id": "99"})
            )
            self.assertFalse(res_missing["ok"])
            self.assertIn("not found", res_missing["error"].lower())

    def test_open_items_persist_across_resets_and_appear_first_in_handoff(self) -> None:
        """Verify open items survive multiple resets, list first in handoff, and honor max_handoff_chars."""
        t0: float = 1_700_000_000.0
        t_box: list[float] = [t0]

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-reset-") as tmp_dir:
            storage = Path(tmp_dir)
            probe = FakeRuntimeProbe(
                running_processes=[
                    {
                        "session_id": "proc_bg",
                        "command": "npm run watch",
                        "status": "running",
                        "uptime_seconds": 30 * 3600,
                    }
                ]
            )
            cfg = FreshContextConfig(gap_minutes=180, max_handoff_chars=420)
            engine, comp, _ = _make_engine(
                config=cfg, probe=probe, storage_dir=storage, clock=lambda: t_box[0]
            )
            engine.on_session_start("sid-chat", conversation_id="agent:main:local:dm:chat-1")

            add_a = json.loads(
                engine.handle_tool_call(
                    "open_items",
                    {"action": "add", "text": "User chose Postgres over SQLite for billing"},
                )
            )
            add_b = json.loads(
                engine.handle_tool_call(
                    "open_items",
                    {"action": "add", "text": "Promised to follow up with billing migration checklist"},
                )
            )
            self.assertTrue(add_a["ok"])
            self.assertTrue(add_b["ok"])

            t_reset_1: float = t0 + 4 * 3600
            t_box[0] = t_reset_1
            messages_1 = [
                _msg(
                    "user",
                    "Let's evaluate Postgres vs SQLite for the new billing service, compare replication, "
                    "backup tooling, operational complexity, and migration costs in detail. " * 3,
                    ts=t0,
                ),
                _msg(
                    "assistant",
                    "Here is the detailed comparison covering replication, backups, locking, and deployment. "
                    "I also wrote the migration outline to /tmp/billing-draft.md.\n- [ ] Verify backup retention",
                    ts=t0 + 20,
                    tool_calls=[
                        {
                            "id": "call_oi_1",
                            "type": "function",
                            "function": {
                                "name": "open_items",
                                "arguments": '{"action": "add", "text": "User chose Postgres over SQLite for billing"}',
                            },
                        }
                    ],
                ),
                _msg("tool", json.dumps(add_a), ts=t0 + 21, tool_call_id="call_oi_1"),
                _msg(
                    "assistant",
                    "Recorded the Postgres decision and saved the migration outline at /tmp/billing-draft.md.",
                    ts=t0 + 25,
                ),
                _msg("user", "Switch topic: check today's weather.", ts=t_reset_1, persisted=False),
            ]

            self.assertTrue(engine.should_compress_preflight(messages_1))
            out_1 = engine.compress(messages_1)
            self.assertEqual(len(comp.compress_calls), 0)
            self.assertEqual(len(out_1), 3)

            handoff_1: str = out_1[0]["content"]
            self.assertLessEqual(len(handoff_1), cfg.max_handoff_chars)
            self.assertIn("Open items:", handoff_1)
            self.assertIn("[#1] User chose Postgres over SQLite for billing", handoff_1)
            self.assertIn("[#2] Promised to follow up with billing migration checklist", handoff_1)
            self.assertIn("session_search", handoff_1)
            # Open items appear before any fallback pattern sections.
            oi_pos: int = handoff_1.index("Open items:")
            for section_label in ("Open drafts:", "Pending decisions:", "Running jobs:"):
                if section_label in handoff_1:
                    self.assertLess(oi_pos, handoff_1.index(section_label))

            # Simulate Hermes's post-compaction on_session_start notification.
            engine.on_session_start(
                "sid-chat",
                boundary_reason="compression",
                old_session_id="sid-chat",
                conversation_id="agent:main:local:dm:chat-1",
            )
            listed_after_r1 = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertEqual(listed_after_r1["count"], 2)

            # Second idle reset later: items still persist until resolved.
            t_reset_2: float = t_reset_1 + 5 * 3600
            t_box[0] = t_reset_2
            messages_2 = [
                _msg("user", "Long weather and travel planning discussion " * 12, ts=t_reset_1),
                _msg("assistant", "Travel itinerary and weather forecast summary complete. " * 6, ts=t_reset_1 + 20),
                _msg("user", "Evening check-in.", ts=t_reset_2, persisted=False),
            ]
            self.assertTrue(engine.should_compress_preflight(messages_2))
            out_2 = engine.compress(messages_2)
            self.assertIn("[#1] User chose Postgres over SQLite for billing", out_2[0]["content"])
            self.assertIn("[#2] Promised to follow up with billing migration checklist", out_2[0]["content"])

            # Resolve both items -> third reset emits no Open items section.
            engine.handle_tool_call("open_items", {"action": "resolve", "id": "1"})
            engine.handle_tool_call("open_items", {"action": "resolve", "id": "2"})
            probe.running_processes = []
            t_reset_3: float = t_reset_2 + 5 * 3600
            t_box[0] = t_reset_3
            messages_3 = [
                _msg("user", "Long evening recap of all tasks completed today. " * 10, ts=t_reset_2),
                _msg("assistant", "Everything is wrapped up cleanly for tonight.", ts=t_reset_2 + 20),
                _msg("user", "Morning!", ts=t_reset_3, persisted=False),
            ]
            out_3 = engine.compress(messages_3)
            self.assertEqual(len(out_3), 2)
            self.assertEqual(out_3[0]["role"], "assistant")

    def test_open_items_caps_age_limit_and_renewal(self) -> None:
        """Verify max_items cap, full-text storage vs hard cap, age limit expiry, and renewal."""
        t0: float = 1_700_000_000.0
        t_box: list[float] = [t0]

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-caps-") as tmp_dir:
            storage = Path(tmp_dir)
            cfg = FreshContextConfig(
                gap_minutes=180,
                open_items_max_items=2,
                open_items_max_item_chars=30,
                open_items_max_stored_chars=80,
                open_items_max_age_days=14.0,
            )
            engine, _, _ = _make_engine(config=cfg, storage_dir=storage, clock=lambda: t_box[0])
            engine.on_session_start("sid-cap", conversation_id="conv-cap")

            # Exceeds handoff display cap (30) but stays under hard storage cap (80): stored in full.
            medium_text: str = "A very long open item description that exceeds thirty characters"
            medium_res = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": medium_text})
            )
            self.assertTrue(medium_res["ok"])
            self.assertFalse(medium_res["truncated"])
            self.assertEqual(medium_res["item"]["text"], medium_text)

            second_res = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": "Second open item"})
            )
            self.assertTrue(second_res["ok"])

            # Cap enforced at 2 active items.
            over_cap = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": "Third open item"})
            )
            self.assertFalse(over_cap["ok"])
            self.assertEqual(over_cap["max_items"], 2)
            self.assertEqual(over_cap["count"], 2)

            # Renew item 2 on day 10 so only item 1 expires on day 15.
            t_box[0] = t0 + 10 * 86400.0
            renew_2 = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": "Second open item"})
            )
            self.assertTrue(renew_2["ok"])
            self.assertTrue(renew_2["renewed"])

            t_box[0] = t0 + 15 * 86400.0
            listed = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertTrue(listed["ok"])
            self.assertEqual([it["id"] for it in listed["items"]], ["2"])

            # Expired item 1 no longer counts toward the cap, so adding a new item succeeds.
            third_now_ok = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": "Third open item"})
            )
            self.assertTrue(third_now_ok["ok"])
            self.assertEqual(third_now_ok["item"]["id"], "3")
            self.assertEqual(third_now_ok["count"], 2)

            # On day 25, item 2 (last renewed day 10 -> 15 days old) expires too.
            t_box[0] = t0 + 25 * 86400.0
            listed_late = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertEqual([it["id"] for it in listed_late["items"]], ["3"])

    def test_open_items_config_and_feature_off_behavior_unchanged(self) -> None:
        """Verify nested/flat/shorthand config parsing and unchanged behavior when feature is off."""
        cfg_nested = FreshContextConfig.from_mapping(
            {
                "open_items": {
                    "enabled": False,
                    "max_items": 7,
                    "max_item_chars": 120,
                    "max_stored_chars": 5000,
                    "max_age_days": 30,
                }
            }
        )
        self.assertFalse(cfg_nested.open_items_enabled)
        self.assertEqual(cfg_nested.open_items_max_items, 7)
        self.assertEqual(cfg_nested.open_items_max_item_chars, 120)
        self.assertEqual(cfg_nested.open_items_max_stored_chars, 5000)
        self.assertEqual(cfg_nested.open_items_max_age_days, 30.0)

        cfg_shorthand = FreshContextConfig.from_mapping({"open_items": False})
        self.assertFalse(cfg_shorthand.open_items_enabled)

        cfg_flat = FreshContextConfig.from_mapping(
            {
                "open_items_enabled": True,
                "open_items_max_items": 5,
                "open_items_max_item_chars": 80,
                "open_items_max_stored_chars": 2500,
                "open_items_max_age_days": 0,
            }
        )
        self.assertTrue(cfg_flat.open_items_enabled)
        self.assertEqual(cfg_flat.open_items_max_items, 5)
        self.assertEqual(cfg_flat.open_items_max_item_chars, 80)
        self.assertEqual(cfg_flat.open_items_max_stored_chars, 2500)
        self.assertEqual(cfg_flat.open_items_max_age_days, 0.0)

        t0: float = 1_700_000_000.0
        t_next: float = t0 + 4 * 3600
        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-off-") as tmp_dir:
            storage = Path(tmp_dir)
            # Pre-populate an item with feature on, then verify feature off ignores it completely.
            on_engine, _, _ = _make_engine(storage_dir=storage, now=t0)
            on_engine.on_session_start("sid-off", conversation_id="conv-off")
            on_engine.handle_tool_call(
                "open_items", {"action": "add", "text": "Should not appear when disabled"}
            )

            off_cfg = FreshContextConfig(gap_minutes=180, open_items_enabled=False)
            off_engine, _, _ = _make_engine(config=off_cfg, storage_dir=storage, now=t_next)
            off_engine.on_session_start("sid-off", conversation_id="conv-off")
            self.assertEqual(off_engine.get_tool_schemas(), [])
            disabled_call = json.loads(
                off_engine.handle_tool_call("open_items", {"action": "list"})
            )
            self.assertFalse(disabled_call["ok"])
            self.assertIn("disabled", disabled_call["error"].lower())

            messages = [
                _msg("user", "Detailed discussion about yesterday's deploy logs. " * 6, ts=t0),
                _msg("assistant", "All services deployed cleanly.", ts=t0 + 20),
                _msg("user", "What is the weather today?", ts=t_next, persisted=False),
            ]
            out = off_engine.compress(messages)
            # No handoff message emitted (matches v0.1.0 behavior).
            self.assertEqual(len(out), 2)
            self.assertEqual(out[0]["role"], "assistant")
            self.assertEqual(out[1]["content"], "What is the weather today?")

    def test_open_items_fail_open_paths(self) -> None:
        """Verify corrupt files, storage I/O failures, and bad tool inputs fail open cleanly."""
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 4 * 3600

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-corrupt-") as tmp_dir:
            storage = Path(tmp_dir)
            store = _PLUGIN.OpenItemsStore(storage_dir=storage)
            engine, _, _ = _make_engine(open_items_store=store, now=t_next)

            # Unbound conversation and invalid tool/action return clean JSON errors.
            no_conv = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertFalse(no_conv["ok"])
            unknown_tool = json.loads(engine.handle_tool_call("other_tool", {}))
            self.assertFalse(unknown_tool["ok"])

            engine.on_session_start("sid-bad", conversation_id="conv-bad")
            bad_action = json.loads(engine.handle_tool_call("open_items", {"action": "drop"}))
            self.assertFalse(bad_action["ok"])
            empty_add = json.loads(engine.handle_tool_call("open_items", {"action": "add", "text": "   "}))
            self.assertFalse(empty_add["ok"])

            # Write corrupt JSON to the conversation's open-items file.
            corrupt_path = store._conversation_path("conv-bad")
            corrupt_path.parent.mkdir(parents=True, exist_ok=True)
            corrupt_path.write_text("{not valid json", encoding="utf-8")

            list_corrupt = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertFalse(list_corrupt["ok"])

            # Reset still succeeds cleanly with fallback handoff despite corrupt open-items file.
            messages = [
                _msg("user", "Long earlier discussion before corrupt file test. " * 8, ts=t0),
                _msg(
                    "assistant",
                    "Saved notes to /tmp/fallback-draft.md and finished the review.",
                    ts=t0 + 20,
                ),
                _msg("user", "New topic after break.", ts=t_next, persisted=False),
            ]
            self.assertTrue(engine.should_compress_preflight(messages))
            out = engine.compress(messages)
            self.assertEqual(len(out), 3)
            self.assertIn("Open drafts: /tmp/fallback-draft.md", out[0]["content"])
            self.assertNotIn("Open items:", out[0]["content"])

        # Raising store (e.g. deleted profile FileNotFoundError) also fails open.
        class _BrokenStore:
            def list_items(self, *args: Any, **kwargs: Any) -> list[Any]:
                raise FileNotFoundError("profile deleted")

            def add_item(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                raise PermissionError("read-only dir")

            def resolve_item(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                raise OSError("disk full")

        broken_engine, _, _ = _make_engine(open_items_store=_BrokenStore(), now=t_next)
        broken_engine.on_session_start("sid-err", conversation_id="conv-err")
        for args in (
            {"action": "list"},
            {"action": "add", "text": "something"},
            {"action": "resolve", "id": "1"},
        ):
            parsed = json.loads(broken_engine.handle_tool_call("open_items", args))
            self.assertFalse(parsed["ok"])
            self.assertIn("error", parsed)

        messages_clean = [
            _msg("user", "Earlier topic that should still reset cleanly. " * 6, ts=t0),
            _msg("assistant", "All done with that topic.", ts=t0 + 15),
            _msg("user", "Fresh question.", ts=t_next, persisted=False),
        ]
        self.assertTrue(broken_engine.should_compress_preflight(messages_clean))
        out_clean = broken_engine.compress(messages_clean)
        self.assertEqual(len(out_clean), 2)

    def test_hermes_tool_injection_dispatch_routing_and_plugin_data_dir(self) -> None:
        """Verify Hermes's real tool injection, sequential routing, toolset gate, and plugin_data_dir."""
        from types import SimpleNamespace

        from agent.agent_init import _inject_context_engine_tools
        from agent.inline_tool_executors import is_context_engine_tool
        from agent.tool_dispatch_helpers import _plan_tool_batch_segments
        from hermes_cli.tools_config import _get_platform_tools

        old_hermes_home: Optional[str] = os.environ.get("HERMES_HOME")
        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-home-") as tmp_dir:
            os.environ["HERMES_HOME"] = tmp_dir
            try:
                enabled = _get_platform_tools({"context": {"engine": "fresh-context"}}, "cli")
                self.assertIn("context_engine", enabled)

                # Default OpenItemsStore (no storage_dir override) writes under plugin_data_dir.
                engine, _, _ = _make_engine(now=1_700_000_000.0)
                stub_agent = SimpleNamespace(
                    context_compressor=engine,
                    tools=[],
                    valid_tool_names=set(),
                    enabled_toolsets=sorted(enabled),
                    session_id="local-test-sid",
                    platform="desktop",
                    model="test-model",
                    _gateway_session_key="agent:main:local:dm:local-test-sid",
                )
                _inject_context_engine_tools(stub_agent)

                tool_names = [t["function"]["name"] for t in stub_agent.tools]
                self.assertEqual(tool_names, ["open_items"])
                self.assertIn("open_items", stub_agent.valid_tool_names)
                self.assertTrue(is_context_engine_tool(stub_agent, "open_items"))

                # Batch planner keeps open_items on the sequential path where context-engine dispatch runs.
                tc = SimpleNamespace(
                    function=SimpleNamespace(
                        name="open_items",
                        arguments='{"action": "list"}',
                    )
                )
                segments = _plan_tool_batch_segments([tc])
                self.assertEqual(len(segments), 1)
                self.assertEqual(segments[0][0], "sequential")

                # Adding via handle_tool_call persists inside <HERMES_HOME>/plugin-data/fresh-context/open_items/.
                res = json.loads(
                    engine.handle_tool_call(
                        "open_items", {"action": "add", "text": "Stored in plugin data dir"}
                    )
                )
                self.assertTrue(res["ok"])
                expected_dir = Path(tmp_dir) / "plugin-data" / "fresh-context" / "open_items"
                self.assertTrue(expected_dir.is_dir())
                self.assertEqual(len(list(expected_dir.glob("*.json"))), 1)
            finally:
                if old_hermes_home is None:
                    os.environ.pop("HERMES_HOME", None)
                else:
                    os.environ["HERMES_HOME"] = old_hermes_home

    def test_prerelease_edge_cases_inf_config_nan_timestamps_clone_and_concurrency(self) -> None:
        """Verify non-finite config/store values, clone _hermes_cfg retention, and concurrent writes."""
        import threading

        cfg_inf = FreshContextConfig.from_mapping(
            {
                "gap_minutes": float("inf"),
                "overnight_reset_hour": float("inf"),
                "open_items": {
                    "max_items": float("inf"),
                    "max_item_chars": float("-inf"),
                    "max_stored_chars": float("nan"),
                    "max_age_days": float("nan"),
                },
            }
        )
        self.assertEqual(cfg_inf.gap_minutes, 180)
        self.assertIsNone(cfg_inf.overnight_reset_hour)
        self.assertEqual(cfg_inf.open_items_max_items, 20)
        self.assertEqual(cfg_inf.open_items_max_item_chars, 200)
        self.assertEqual(cfg_inf.open_items_max_stored_chars, 4000)
        self.assertEqual(cfg_inf.open_items_max_age_days, 14.0)

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-edge-") as tmp_dir:
            storage = Path(tmp_dir)
            store = _PLUGIN.OpenItemsStore(storage_dir=storage)
            t0: float = 1_700_000_000.0

            # Non-finite created_at is skipped; non-finite updated_at falls back to created_at.
            conv_path = store._conversation_path("conv-nan")
            conv_path.parent.mkdir(parents=True, exist_ok=True)
            conv_path.write_text(
                '{"version": 1, "conversation_key": "conv-nan", "next_seq": 3, "items": ['
                '{"id": "1", "text": "bad created", "created_at": NaN, "updated_at": 1700000000.0},'
                '{"id": "2", "text": "bad updated", "created_at": 1700000000.0, "updated_at": Infinity}'
                "]}\n",
                encoding="utf-8",
            )
            loaded = store.list_items("conv-nan", now=t0 + 60.0, max_age_days=14.0)
            self.assertEqual([item.id for item in loaded], ["2"])
            self.assertEqual(loaded[0].updated_at, t0)

            # Concurrent writers on the same conversation lose zero updates.
            errors: list[BaseException] = []

            def _worker(worker_idx: int) -> None:
                try:
                    for j in range(5):
                        res = store.add_item(
                            "conv-concurrent",
                            f"Worker {worker_idx} item {j}",
                            now=t0 + worker_idx * 10 + j,
                            max_items=20,
                            max_stored_chars=4000,
                            max_age_days=14.0,
                        )
                        if not res.get("ok"):
                            raise AssertionError(f"Unexpected failure: {res}")
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(idx,)) for idx in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            self.assertEqual(errors, [])
            final_items = store.list_items("conv-concurrent", now=t0 + 100.0, max_age_days=14.0)
            self.assertEqual(len(final_items), 20)
            self.assertEqual(len({item.id for item in final_items}), 20)

            # clone_for_agent preserves _hermes_cfg for downstream clones.
            engine, _, _ = _make_engine(storage_dir=storage, now=t0)
            engine._hermes_cfg = {"compression": {"threshold": 0.65}}
            cloned = engine.clone_for_agent()
            self.assertEqual(cloned._hermes_cfg, {"compression": {"threshold": 0.65}})

    def test_open_items_full_text_storage_list_and_handoff_item_shortening(self) -> None:
        """Verify full text is stored and returned by list while handoff shortens past max_item_chars."""
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 4 * 3600

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-fulltext-") as tmp_dir:
            storage = Path(tmp_dir)
            cfg = FreshContextConfig(
                gap_minutes=180,
                max_handoff_chars=1200,
                open_items_max_item_chars=80,
                open_items_max_stored_chars=4000,
            )
            engine, _, _ = _make_engine(config=cfg, storage_dir=storage, clock=lambda: t0)
            engine.on_session_start("sid-full", conversation_id="conv-full")

            long_decision: str = (
                "Decided on option B for #41: draft the follow-up comment covering "
                "backward compatibility, migration notes, and exact rollback steps before merging."
            )
            self.assertGreater(len(long_decision), 80)

            added = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": long_decision})
            )
            self.assertTrue(added["ok"])
            self.assertFalse(added["truncated"])
            self.assertEqual(added["item"]["text"], long_decision)

            short_item: str = "Send invoice on Monday"
            added_short = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": short_item})
            )
            self.assertTrue(added_short["ok"])
            self.assertFalse(added_short["truncated"])

            listed = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertTrue(listed["ok"])
            self.assertEqual(listed["items"][0]["text"], long_decision)
            self.assertEqual(listed["items"][1]["text"], short_item)

            engine._clock = lambda: t_next
            messages = [
                _msg("user", "Long earlier discussion about issue #41 and release options. " * 12, ts=t0),
                _msg("assistant", "Recorded the decision and ready to move on. " * 8, ts=t0 + 20),
                _msg("user", "New topic after break.", ts=t_next, persisted=False),
            ]
            self.assertTrue(engine.should_compress_preflight(messages))
            out = engine.compress(messages)
            handoff: str = out[0]["content"]

            self.assertLessEqual(len(handoff), cfg.max_handoff_chars)
            self.assertIn("... [shortened]", handoff)
            self.assertNotIn("before merging.", handoff)
            self.assertIn(f"[#2] {short_item}", handoff)
            self.assertIn("open_items list", handoff)
            self.assertIn("Some open items above were shortened", handoff)
            self.assertIn("session_search", handoff)

            # Verify the shortened item display text obeys max_item_chars.
            item_1_line: str = next(
                line for line in handoff.splitlines() if line.startswith("- [#1] ")
            )
            item_1_display: str = item_1_line[len("- [#1] ") :]
            self.assertLessEqual(len(item_1_display), 80)
            self.assertTrue(item_1_display.endswith("... [shortened]"))

            # Resolve the long item: remaining short item produces no shortened marker or note.
            engine.handle_tool_call("open_items", {"action": "resolve", "id": "1"})
            out_short_only = engine.compress(messages)
            handoff_short: str = out_short_only[0]["content"]
            self.assertIn(f"[#2] {short_item}", handoff_short)
            self.assertNotIn("... [shortened]", handoff_short)
            self.assertNotIn("Some open items above were shortened", handoff_short)

    def test_handoff_whole_limit_reserves_shortened_note_for_items_and_fallback(self) -> None:
        """Verify max_handoff_chars always preserves the intact shortened note for items and fallback."""
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 4 * 3600

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-hlimit-") as tmp_dir:
            storage = Path(tmp_dir)
            cfg = FreshContextConfig(
                gap_minutes=180,
                max_handoff_chars=320,
                open_items_max_item_chars=200,
            )
            engine, _, _ = _make_engine(config=cfg, storage_dir=storage, clock=lambda: t0)
            engine.on_session_start("sid-hlim", conversation_id="conv-hlim")

            for idx in range(5):
                res = json.loads(
                    engine.handle_tool_call(
                        "open_items",
                        {
                            "action": "add",
                            "text": f"Open item number {idx + 1} with enough detail to exceed handoff budget cleanly",
                        },
                    )
                )
                self.assertTrue(res["ok"])

            engine._clock = lambda: t_next
            messages = [
                _msg("user", "Long earlier planning session covering five open items. " * 14, ts=t0),
                _msg("assistant", "All five open items were recorded cleanly. " * 10, ts=t0 + 20),
                _msg("user", "Fresh morning question.", ts=t_next, persisted=False),
            ]
            out = engine.compress(messages)
            handoff: str = out[0]["content"]

            self.assertLessEqual(len(handoff), 320)
            self.assertIn("Note: Handoff was shortened.", handoff)
            self.assertIn("open_items list", handoff)
            self.assertIn("session_search", handoff)
            self.assertIn("before acting on a shortened line.", handoff)
            self.assertTrue(handoff.endswith("before acting on a shortened line."))

        # Pattern-based fallback lines only (no open_items stored) hitting max_handoff_chars.
        fallback_items = _PLUGIN.HandoffItems(
            open_drafts=[
                "/tmp/very-long-release-notes-draft-section-one.md",
                "/tmp/very-long-release-notes-draft-section-two.md",
            ],
            pending_decisions=[
                "Confirm final API schema migration window with backend and mobile owners",
                "Approve customer communication schedule and rollout announcement copy",
            ],
            running_jobs=["proc_1 (python scripts/long_running_backfill.py --all-shards)"],
        )
        rendered_fallback: str = _PLUGIN.build_handoff_text(fallback_items, max_chars=260)
        self.assertLessEqual(len(rendered_fallback), 260)
        self.assertIn("Note: Handoff was shortened.", rendered_fallback)
        self.assertIn("open_items list", rendered_fallback)
        self.assertIn("session_search", rendered_fallback)
        self.assertTrue(rendered_fallback.endswith("before acting on a shortened line."))

        # Tight config minimum (200 chars): note itself is still never cut.
        tight_cfg = FreshContextConfig.from_mapping({"max_handoff_chars": 120})
        self.assertEqual(tight_cfg.max_handoff_chars, 200)
        rendered_tight: str = _PLUGIN.build_handoff_text(
            fallback_items, max_chars=tight_cfg.max_handoff_chars
        )
        self.assertLessEqual(len(rendered_tight), 200)
        self.assertTrue(rendered_tight.startswith("[FRESH CONTEXT HANDOFF]"))
        self.assertIn("Note: Handoff was shortened.", rendered_tight)
        self.assertTrue(rendered_tight.endswith("before acting on a shortened line."))

        # Feature off (open_items_enabled=False): shortened fallback note omits disabled open_items tool.
        rendered_off: str = _PLUGIN.build_handoff_text(
            fallback_items, max_chars=220, open_items_enabled=False
        )
        self.assertLessEqual(len(rendered_off), 220)
        self.assertIn("Note: Handoff was shortened.", rendered_off)
        self.assertIn("session_search", rendered_off)
        self.assertNotIn("open_items", rendered_off)
        self.assertTrue(rendered_off.endswith("before acting on a shortened line."))

    def test_open_items_hard_storage_limit(self) -> None:
        """Verify only the hard storage limit (default 4000) truncates on add and reports truncated=True."""
        t0: float = 1_700_000_000.0
        t_box: list[float] = [t0]

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-hardcap-") as tmp_dir:
            storage = Path(tmp_dir)
            engine, _, _ = _make_engine(storage_dir=storage, clock=lambda: t_box[0])
            engine.on_session_start("sid-hard", conversation_id="conv-hard")

            under_hard_cap: str = "A" * 3500
            res_under = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": under_hard_cap})
            )
            self.assertTrue(res_under["ok"])
            self.assertFalse(res_under["truncated"])
            self.assertEqual(len(res_under["item"]["text"]), 3500)

            over_hard_cap: str = "B" * 4500
            res_over = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": over_hard_cap})
            )
            self.assertTrue(res_over["ok"])
            self.assertTrue(res_over["truncated"])
            self.assertEqual(len(res_over["item"]["text"]), 4000)
            self.assertTrue(res_over["item"]["text"].endswith("..."))

            # Re-adding the same oversized text renews item 2 instead of duplicating it.
            t_box[0] = t0 + 300.0
            res_renew = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": over_hard_cap})
            )
            self.assertTrue(res_renew["ok"])
            self.assertTrue(res_renew["renewed"])
            self.assertTrue(res_renew["truncated"])
            self.assertEqual(res_renew["item"]["id"], "2")
            self.assertEqual(res_renew["count"], 2)

            listed = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertEqual(len(listed["items"][0]["text"]), 3500)
            self.assertEqual(len(listed["items"][1]["text"]), 4000)

    def test_open_items_loads_v020_store_file_unchanged(self) -> None:
        """Verify existing 0.2.0 store files (including pre-truncated items) load unchanged."""
        t0: float = 1_700_000_000.0
        t_next: float = t0 + 4 * 3600

        with tempfile.TemporaryDirectory(prefix="hermes-fresh-ctx-v020-") as tmp_dir:
            storage = Path(tmp_dir)
            store = _PLUGIN.OpenItemsStore(storage_dir=storage)
            conv_key: str = "agent:main:local:dm:legacy-conv"
            legacy_cut_text: str = (
                "Decided to draft the follow-up comment on #41 covering all migration edge cases "
                "and backward compatibility guarantees before posting it to the thread (option"
            )
            legacy_cut_text = legacy_cut_text[:197].rstrip() + "..."
            self.assertLessEqual(len(legacy_cut_text), 200)

            v020_payload: dict[str, Any] = {
                "version": 1,
                "conversation_key": conv_key,
                "next_seq": 3,
                "items": [
                    {
                        "id": "1",
                        "text": legacy_cut_text,
                        "created_at": t0,
                        "updated_at": t0,
                    },
                    {
                        "id": "2",
                        "text": "Short legacy item",
                        "created_at": t0 + 10.0,
                        "updated_at": t0 + 10.0,
                    },
                ],
            }
            conv_path = store._conversation_path(conv_key)
            conv_path.parent.mkdir(parents=True, exist_ok=True)
            conv_path.write_text(json.dumps(v020_payload, indent=2) + "\n", encoding="utf-8")

            engine, _, _ = _make_engine(open_items_store=store, clock=lambda: t_next)
            engine.on_session_start("sid-legacy", conversation_id=conv_key)

            listed = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertTrue(listed["ok"])
            self.assertEqual(listed["count"], 2)
            self.assertEqual(listed["items"][0]["id"], "1")
            self.assertEqual(listed["items"][0]["text"], legacy_cut_text)
            self.assertEqual(listed["items"][1]["id"], "2")
            self.assertEqual(listed["items"][1]["text"], "Short legacy item")

            # Adding a new >200-char item preserves next_seq and stores full text without altering legacy items.
            new_long_text: str = "New 0.2.1 open item text " + ("detail " * 40)
            added_3 = json.loads(
                engine.handle_tool_call("open_items", {"action": "add", "text": new_long_text})
            )
            self.assertTrue(added_3["ok"])
            self.assertFalse(added_3["truncated"])
            self.assertEqual(added_3["item"]["id"], "3")
            self.assertEqual(added_3["item"]["text"], new_long_text.strip())

            listed_after = json.loads(engine.handle_tool_call("open_items", {"action": "list"}))
            self.assertEqual([it["id"] for it in listed_after["items"]], ["1", "2", "3"])
            self.assertEqual(listed_after["items"][0]["text"], legacy_cut_text)
            self.assertEqual(listed_after["items"][2]["text"], new_long_text.strip())


if __name__ == "__main__":
    unittest.main()
