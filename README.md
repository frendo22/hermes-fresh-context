# hermes-fresh-context

A Hermes Agent context engine plugin that keeps one permanent conversation (such as a Desktop Bot Chat) while starting the model's working context fresh after a human idle gap.

## What it does

- Wraps Hermes's built-in `ContextCompressor` so normal size-based compaction and manual `/compress` keep working.
- Before answering a new human message, checks how old the previous **human** message is.
- Ignores non-human messages (cron reports, background process notifications, internal notifications, bot-to-bot DMs, synthetic scaffolding) when measuring the gap.
- Checks for pending state before resetting: unanswered tool calls, running background processes, active delegated subagents, pending approvals or clarify prompts, or an unanswered assistant question/draft.
- When the gap (or optional quiet-hours/overnight boundary) is reached and nothing is pending, replaces the active working context with a short deterministic handoff (or empty when nothing is open) via Hermes's standard in-place compaction commit. Older turns stay in the same session, stay visible in history, and become searchable via `session_search`.
- Fails open: any error in fresh-context logic leaves the conversation untouched.

## Configuration

Add to the target profile's `config.yaml`:

```yaml
context:
  engine: "fresh-context"

fresh_context:
  gap_minutes: 180
  # Optional: reset once after local quiet hours end or at a local hour boundary
  # quiet_hours:
  #   start: "23:00"
  #   end: "07:00"
  # overnight_reset_hour: 4
  # overnight_min_gap_minutes: 30
  max_handoff_chars: 1200
```

Set `context.engine: "compressor"` to disable and return to the built-in compressor.
