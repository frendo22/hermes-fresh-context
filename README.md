# hermes-fresh-context

A Hermes Agent context engine plugin that keeps one permanent conversation (such as a Desktop Bot Chat) while starting the model's working context fresh after a human idle gap.

## What it does

- Wraps Hermes's built-in `ContextCompressor` so normal size-based compaction and manual `/compress` keep working.
- Before answering a new human message, checks how old the previous **human** message is.
- Ignores non-human messages (cron reports, background process notifications, internal notifications, bot-to-bot DMs, synthetic scaffolding) when measuring the gap.
- Checks for pending state before resetting: unanswered tool calls, running background processes, active delegated subagents, pending approvals or clarify prompts, or an unanswered assistant question/draft.
- When the gap (or optional quiet-hours/overnight boundary) is reached and nothing is pending, replaces the active working context with a short deterministic handoff (or empty when nothing is open) via Hermes's standard in-place compaction commit. Older turns stay in the same session, stay visible in history, and become searchable via `session_search`.
- Fails open: any error in fresh-context logic leaves the conversation untouched.

## Install

```bash
hermes plugins install frendo22/hermes-fresh-context
hermes plugins enable fresh-context
```

Then set the configuration below and restart the gateway. Tested on Hermes Agent 0.23.4.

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

## What it touches

- No network calls, no shell commands, no background processes, no credentials, no telemetry.
- Reads only the active conversation and Hermes's in-process state for pending work (background processes, delegated subagents, approvals, clarify prompts).
- The handoff is built deterministically from the conversation, with no extra model call.
- It wraps the built-in `ContextCompressor` and reads a few Hermes internals that are not yet part of the public plugin API, so a Hermes release can break it. It fails open when that happens.

## Tests

```bash
python3 -m unittest discover -s tests
```

## License

MIT
