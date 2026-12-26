## Project Overview

This repository contains a Telegram bot with:

- keyword / mention activation
- PostgreSQL / Neon-backed conversation history
- token-aware context trimming
- image support
- allowlist-based access control
- global active-model switching persisted in the database

The bot is no longer "OpenAI only". `agent.py` routes requests by model name to OpenAI, xAI, or Gemini via `MODEL_PROVIDERS` and LangChain's `init_chat_model()`.

## Project Structure & Module Organization

- Core runtime files at repo root: `bot.py` (entrypoint), `agent.py` (LangChain agent construction, provider/model routing via `MODEL_PROVIDERS`, checkpoint compaction, and request-time trimming), `conversation_summary.py` (`ConversationCompactor` and summary helpers), `tools.py` (agent tools: web search and page fetch), `prompt_builder.py` (system prompt construction and message formatting), `cache.py` (TTL cache helpers), `config.py` (env-driven settings), `app_factory.py` (composition for `bot.py`), `model_registry.py`, and `token_budget.py`.
- `handlers/` is a package for Telegram handlers and commands (`handlers/__init__.py` facade plus `handler_deps`, `authorization`, `request_processor`, `message_handlers`, `command_handlers`).
- `database/` is a package for PostgreSQL/Neon persistence (`database/__init__.py` `Database` facade plus `db_connection`, `message_repository`, `access_repository`, `settings_repository`, `summary_audit_repository`).
- Operational docs live in `README.md` and `AGENTS.md`.
- Utility scripts are in `scripts/` (`setup_checkpointer.py`, `cleanup_retention.py`).
- Unit tests live in `tests/` (pytest; no database or `.env` required).

## Architecture

### Core Components

1. `bot.py` wires together config, database, the checkpointer, prompt builder, agent, and Telegram handlers.
2. `config.py` loads `.env` and validates required settings.
3. `database/` owns PostgreSQL persistence, cached lookups, and global settings such as active model and active personality (schema itself is Alembic-managed — see Database Schema below).
4. `handlers/` implements Telegram message handlers and bot commands.
5. `agent.py` builds the LangChain agent (`create_agent` + `init_chat_model`), maps the active model to a provider via `MODEL_PROVIDERS`, applies the `wrap_model_call` trimming middleware before each reply-model call, and calls `_compact_if_needed()` before every checkpoint update. A final `wrap_model_call` runs innermost to append the per-call context block after trimming.
6. `prompt_builder.py` builds system prompts (persona, generated tool section, conventions), the per-call `## Current context` message, and normalizes message payloads for the agent.
7. The checkpointer (`PostgresSaver`, keyed by chat_id thread) persists conversation state as a rolling summary plus at most the last exchange. Compaction is the sole bound on active checkpoint state. Token counting and model-input trimming remain separate.
8. `cache.py` provides a small TTL cache used by the database layer.
9. `tools.py` builds the agent's tools: a web search tool always named `web_search` (Tavily when `TAVILY_API_KEY` is set, else a DuckDuckGo fallback — both wrapped to a single `query` argument) and a page-fetch tool, wired into the agent via `create_agent`. With `MESSAGE_SEARCH_ENABLED` set, it also registers `search_messages` (`message_search.py`): keyword full-text search over the current chat's `messages` rows, with dates in Asia/Singapore.
10. `conversation_summary.py` owns pure compaction logic: the summary prompt, historical image sanitization, summary validation, keep-suffix selection, and `ConversationCompactor.plan()`. It holds no graph reference — `agent.Agent` owns checkpoint access and the fail-open boundary.

### Provider / API Routing

`agent.py` is the source of truth: `MODEL_PROVIDERS` maps each supported model name to its provider, and `resolve_model()` turns that into the provider-prefixed id (`"<provider>:<model>"`) passed to LangChain's `init_chat_model()`, which builds the actual chat model per provider. `openai_client.py` and `token_manager.py` have been retired — the agent (`agent.py`, built on `create_agent`) now owns model routing, checkpoint compaction, and context trimming.

- OpenAI models use `init_chat_model` with the `openai` provider
- xAI models use the `xai` provider
- Gemini models use the `google_genai` provider

Do not document or add models outside `MODEL_PROVIDERS` unless the code is updated as well.

### Message Flow

1. A text, photo, or voice message arrives.
2. `handlers.extract_keyword()` checks for `chatgpt` and optional `@BOT_USERNAME`.
3. Authorization is checked.
4. The incoming user message is stored in `messages`.
5. History is loaded from the checkpoint thread for the chat.
6. Before the incoming message is appended, `Agent._compact_if_needed()` replaces active state with a summary plus the last exchange if uncompacted conversation tokens have reached `SUMMARIZATION_TRIGGER`. This runs on triggered and passive messages alike. Compaction failure leaves checkpoint state unchanged.
7. `agent.py`'s trimming middleware (`wrap_model_call`) keeps as much recent context as possible while reserving response tokens.
8. `prompt_builder` builds the static system prompt and provider-specific message format; the context middleware then appends the `## Current context` block (date/time, reply context) after the trimmed history.
9. `agent.run()` continues the LangChain agent reply/tool loop with the active provider.
10. On success, the assistant response is stored and sent back to Telegram. API failures raise `CompletionError` and are shown to the user without persisting an assistant message.

### Context Storage (Private and Group)

- Non-triggering **text** messages are stored in both private DMs and groups (audit `messages` table + checkpoint via `append_context_message`), even when they do not trigger a reply.
- Non-triggering photo posts are no longer ignored: every photo is persisted on arrival (summarized and stored) so it can be referenced later — see Image Handling.
- Voice notes are always passive context: they never trigger a reply, and every voice note is transcribed and stored on arrival regardless of who sent it — see Voice Handling.
- Group user messages are formatted as `[Name]: message` before model submission; private messages are stored as plain text.
- Replies still require `chatgpt` or `@BOT_USERNAME`, and authorization is still checked before the model runs.
- Stored messages in the application `messages` table are retained for `MESSAGE_RETENTION_DAYS` (default 30 days) via a global age-based delete run by `scripts/cleanup_retention.py`; set `MESSAGE_RETENTION_DAYS=0` to disable. `/stats`'s reported "Since" date reflects the oldest row currently retained, not necessarily the chat's true first message, once retention has pruned older rows.
- Latest LangGraph checkpoint state is a rolling summary plus at most the last exchange. Compaction runs before every checkpoint update — triggered or passive — so a purely passive chat is bounded too, including one that only ever receives passive voice notes. Historical checkpoint rows are pruned to the newest checkpoint per thread by a global sweep in `scripts/cleanup_retention.py` (same preDeployCommand step); a chat whose compaction keeps failing open can still grow its *active* checkpoint state without limit, since the sweep only removes superseded historical rows, not the current one.
- `/clear` removes the current checkpoint's summary and recent messages; it does not delete `messages` or `conversation_summaries` audit rows.
- A `conversation_summaries` audit row is inserted after the compacting `update_state` succeeds. Audit failures are logged and never block compaction or replies.

### Image Handling

- `photo_handler()` runs on every photo. When the caption activates the bot, the image is sent to the reply model and answered on the arrival turn; when it does not, the photo is still persisted passively (no reply is sent).
- The `messages` audit table stores a text marker such as `[image] <caption>` for both
  triggered and passive photos. Once the image is persisted, that row is rewritten in
  place to the same `[image #<id>] <caption> — <summary>` marker the checkpoint holds,
  so the audit log mirrors what the model sees. The group `[sender]:` prefix is omitted
  because the audit table keeps `sender_name` in its own column. The rewrite is
  fail-open and the row keeps the plain `[image]` marker if it does not happen.
- On a triggering photo, the actual image bytes are converted to a data URL and sent to the reply model on the arrival turn at full fidelity.
- A fail-open path (`Agent.persist_image`) describes the image with `VISION_SUMMARY_MODEL`, stores the raw bytes + summary in the `images` table, and writes an `[image #<id>] <summary>` marker into the checkpoint. A triggered photo rewrites its raw-image message in place (same message id); a passively persisted photo appends the marker (fresh id). Any failure leaves state unchanged and is never surfaced to the user.
- When a triggering message replies to an earlier photo, the handler resolves that photo's stored `[image #<id>]` (via `get_image_by_message_id`, persisting it on the fly if it was not stored yet) and passes it as reply context so the agent can call `get_image(<id>)`.
- The agent can call the `get_image(image_id)` tool to pull a stored image back into context as a multimodal tool result when the summary is not enough. Retrieval is chat-scoped: a chat can only fetch its own images.
- Persisted image bytes are retained for `IMAGE_RETENTION_DAYS` (default 30 days) via a global age-based delete run by `scripts/cleanup_retention.py`; set `IMAGE_RETENTION_DAYS=0` to disable. When rows were actually deleted, the script follows up with `VACUUM (FULL, ANALYZE) images`, because a plain delete only leaves reusable dead pages and the reported database size stays flat. Pruning is safe by construction: the `[image #<id>] <summary>` marker lives in the checkpoint and the `messages` audit row, so `get_image` on a pruned id degrades to "Image #N not found." with the description still in context, and a reply to a pruned photo hits `_resolve_reply_image_ref`'s existing re-persist path and re-ingests it from Telegram under a fresh id.
- For summary generation only, historical data-URL image blocks are replaced with `[image omitted]` (captions and surrounding text are preserved). The checkpoint messages themselves are never mutated by that sanitization.

### Voice Handling

- `voice_handler()` runs on every voice note (`filters.VOICE`). Voice notes are **passive context only** — the bot never replies to one. To ask about a voice note, send a normal `chatgpt` message; the transcript is already in history.
- Like non-triggering text, voice notes are stored from anyone in the chat; no authorization check runs, because nothing is being asked of the bot.
- `transcription.transcribe()` owns the sole call to OpenAI's audio endpoint. It is not a LangChain chat model and is absent from `MODEL_PROVIDERS`.
- The transcript is stored as a `[voice] <transcript>` marker in both the `messages` audit table and the checkpoint, via the same `add_message` + `append_context_message` path non-triggering text uses. The group `[Name]: ` prefix is applied by `prompt_builder`, so a DM shows a bare `[voice] ...`.
- Raw audio is not persisted — only the transcript.
- Everything fails open. Over the duration cap, an API failure, or a silent recording all yield a bare `[voice]` marker; a Telegram download failure stores nothing. None of it is surfaced to the user.
- A caption attached to a voice note is currently not preserved — only the transcript is stored; the caption text itself is dropped.

### Scheduled Prompts

- **Currently paused.** The whole feature is gated on `SCHEDULER_ENABLED`
  (default off): when off, the runner task is not started and the three
  schedule tools are not registered. The 30-second poll below keeps the Neon
  compute from ever auto-suspending, which exhausted the free-plan compute
  quota in September 2026. Re-enable only once the runner stops polling on a
  fixed interval.
- The agent has three tools — `schedule_prompt`, `list_schedules`,
  `cancel_schedule` — so scheduling is conversational. There is no `/schedule`
  command and no callback handler.
- Any user already authorized to chat can create a schedule. Abuse is bounded by
  guardrails, not by an admin gate: 10 schedules per chat, 500-character
  prompts, and a one-hour minimum interval. `created_by` records who made each.
- `schedule_prompt` takes a 5-field `cron` (recurring) or an ISO `at` (one-shot),
  both read in **Asia/Singapore**. `next_run_at` is stored UTC; every
  user-facing time is rendered SGT.
- The model writes the stored `prompt`, and it must be self-contained — it is
  replayed cold at fire time, so "give me..." and "what we just discussed" have
  to be resolved into absolutes at creation. The confirmation echoes the stored
  prompt so a bad rewrite is visible immediately.
- `scheduler.py` polls `scheduled_prompts` every 30 seconds from a task started
  in `bot.py`'s `post_init`. The database is the only source of truth, so
  restarts and redeploys need no re-registration.
- A firing runs through `RequestProcessor.process_agent_turn` — the same path as
  a real message — so compaction, trimming, context and persistence are
  identical. It uses whatever `active_model` and `active_personality` are live
  at fire time, and its `messages` rows obey `MESSAGE_RETENTION_DAYS`.
- `process_agent_turn` handles its own errors and reports success through its
  return value; that boolean is the runner's only failure signal.
- `Agent.run()` holds the per-chat lock (`_context_lock_for`) for the whole
  turn. The runner is a separate asyncio task sharing a `thread_id` with live
  handlers, so without it a firing could interleave with a real message and
  drop a turn from checkpoint state. PTB itself processes updates one at a
  time (`max_concurrent_updates=1`), so this runner is the only source of
  concurrent turns. The lock is per chat, so unrelated chats still overlap.
- `fire_due` runs due schedules one at a time. At this bot's scale that costs
  at most a short delay when several chats share a cadence; the per-chat lock
  above is what would make concurrent dispatch safe if it ever matters.
- Missed firings during downtime are skipped, never backfilled. A failed firing
  posts nothing to the chat, and a schedule is auto-disabled after 5 consecutive
  failures. A one-shot is deleted after it fires, successfully or not.

### Personality Behavior

- Private chats always use the default private system prompt.
- Group chats can use a database-backed personality prompt.
- `active_personality` is a single global setting, not per-chat.
- If the active personality has no matching row in `personality`, the default group prompt is used.
- A personality prompt replaces only the persona. The generated tool section and the conventions (no Markdown, `[Name]:` prefixes, `[image #N]` markers) are appended after it by `prompt_builder.py` and cannot be overridden.
- Because it replaces the whole persona, a personality row also drops the default behavior bullets — including `Never discuss which model or provider you are` and the conciseness rule. Restate anything you want to keep. Full guidance for writing one is in the comment above `agent.SYSTEM_PROMPT`.

### Active Model Behavior

- On startup, `bot.py` calls `db.init_active_model(config.DEFAULT_MODEL)`.
- After that, the effective reply model comes from `active_model`, not directly from `.env`.
- `/model` updates the database, then calls `agent.set_model()` to rebuild the live chat model for the new provider.
- The summary model is fixed by `SUMMARY_MODEL` and is independent of `/model`.

### Open Access Behavior

- `open_access` is a single global setting (`enabled`, `expires_at`), following the same shape as `active_model`/`active_personality`.
- `/openbot on [duration]` (admin-only) enables it; `duration` is optional (`30m`, `2h`, `1d` — minutes/hours/days), defaulting to 4h so it can't be left on indefinitely by accident. `/openbot off` disables it immediately. Bare `/openbot` reports current state.
- `handlers.authorization.is_authorized()` checks `open_access` (after the main-user check, before the allowlist) — when enabled and not expired, any user is authorized without an allowlist lookup.
- Expiry is evaluated lazily on read (`SettingsRepository.get_open_access()`), not by a background job. The scheduled-prompt runner (`scheduler.py`) is the only background loop here and it only fires `scheduled_prompts` rows; it never touches open access. A row can sit `enabled=TRUE` past its `expires_at` between reads; every read (including the authorization check) recomputes effective state against the current time, so nothing ever authorizes past expiry.
- `is_main_authorized_user()` is unaffected — admin commands stay restricted to the main authorized user even while open access is on.
- State is also surfaced in `/allowlist` output so the admin doesn't forget it's left on.

## Build, Test, and Development Commands

- Install deps: `pip install -r requirements.txt`
- Install test deps: `pip install -r requirements-dev.txt`
- Apply database migrations: `alembic upgrade head`
- Run unit tests: `pytest tests/ -v`
- Run bot locally: `python3 bot.py`
- Start via helper script (creates/uses `venv`): `./start.sh`
- Build container: `docker build -t telegram-gpt .`
- Run with compose/env file: `docker compose up -d --build`

### Local

```bash
python3 bot.py
```

### Startup Script

```bash
./start.sh
```

`start.sh` creates or reuses `venv/`, installs dependencies, applies migrations, and launches the bot.

### Docker

```bash
docker compose up -d --build
docker compose logs -f
docker compose down
```

### Unit Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python3 -m py_compile *.py
pytest tests/ -v
```

Tests cover pure logic only (no Telegram, database, or live API calls):

- `handlers.extract_keyword()` — activation keyword and `@mention` stripping
- `prompt_builder.PromptBuilder.format_messages()` — group prefixes and vision payload formatting
- `agent.trim_messages()` / `agent.count_message_tokens()` — context window trimming (`tests/test_trimming.py`)
- `conversation_summary.ConversationCompactor.plan()` / `select_keep_suffix()` — checkpoint compaction planning (`tests/test_conversation_summary.py`)
- `conversation_summary.ConversationCompactor.plan()` / `select_keep_suffix()` — checkpoint compaction planning (`tests/test_conversation_summary.py`)
- `agent.resolve_model()` / `MODEL_PROVIDERS` — model/provider validation used by `/model` (`tests/test_model_resolution.py`)
- `scheduling.create_schedule()` / `next_run_from_cron()` / `render_schedule_list()` — cadence math, guardrails, and tool output (`tests/test_scheduling.py`)
- `scheduler.ScheduledRunner.fire_due()` — due selection, advancement, and the failure cutout (`tests/test_scheduler.py`)
- `tests/test_config.py`, `tests/test_prompt_builder.py`, `tests/test_tools.py`, `tests/test_agent.py`, `tests/test_extract_keyword.py`, `tests/test_transcription.py` cover config validation, prompt formatting, tools, agent wiring, keyword extraction, and voice transcription respectively

CI runs the same compile and pytest steps on pull requests and pushes to `main` (`.github/workflows/ci.yml`).

## Deployment

- Two Railway environments: `production` (tracks the `main` branch) and `dev` (tracks the `dev` branch), each with its own Telegram bot and Neon database branch.
- `.github/workflows/deploy-railway.yml` auto-deploys on push: `dev` → the Railway `dev` environment, `main` → `production`. No manual `railway up` needed for normal development.
- Each environment's Railway `preDeployCommand` runs `alembic upgrade head && python scripts/setup_checkpointer.py && python scripts/cleanup_retention.py` before the bot starts — the first applies the Alembic-managed app schema, the second (idempotent) creates/upgrades the LangGraph checkpointer tables (versioned by `langgraph-checkpoint-postgres`, intentionally not part of Alembic), and the third (idempotent, fail-open) prunes old `messages` rows, old `images` rows, and superseded historical checkpoint rows.

## Branching & Release Workflow

- Two long-lived branches: `dev` (staging) and `main` (production). Do new work on `dev`, or on a short-lived branch merged into `dev`.
- Pushing to `dev` auto-deploys to the Railway `dev` environment (its own bot + Neon database branch) — use this to verify changes against a real bot before they reach users.
- Promote `dev` → `main` via a pull request (`gh pr create --base main --head dev`), not a local merge and direct push. This keeps a reviewable diff and CI status visible before anything reaches production.
- `main` is a protected branch: direct pushes are blocked and the `CI` workflow must pass before a PR can merge.
- Merge method is a manual choice at merge time (GitHub has no per-base-branch enforcement for this): squash-and-merge feature branches into `dev`, but use a plain merge commit for `dev` → `main` promotion PRs so `main`'s history stays a readable sequence of releases rather than one flattened commit.

## Database Schema

Expected tables:

- `messages`
- `granted_users`
- `personality`
- `active_personality`
- `active_model`
- `open_access`
- `conversation_summaries`
- `images`
- `scheduled_prompts`

Important details:

- `granted_users` includes `first_name` and `username`
- `active_model` persists the globally selected model
- `active_personality` is a single-row table
- `open_access` is a single-row table (`enabled`, `expires_at`) backing the `/openbot` toggle
- `conversation_summaries` is an audit-only table and is never read by the agent
- `scheduled_prompts` is the durable store for agent-created schedules; `cron IS NULL` marks a one-shot
- Schema is version-controlled via Alembic migrations in `alembic/versions/`, applied with `alembic upgrade head` (not created automatically on boot)

## Configuration

Relevant environment variables:

- `TELEGRAM_BOT_TOKEN`
- `AUTHORIZED_USER_ID`
- `OPENAI_API_KEY`
- `DATABASE_URL`
- `BOT_USERNAME`
- `XAI_API_KEY`
- `GEMINI_API_KEY`
- `DEFAULT_MODEL`
- `MODEL_TIMEOUT`
- `MAX_CONTEXT_TOKENS`
- `MAX_OUTPUT_TOKENS`
- `SUMMARY_MODEL`
- `VISION_SUMMARY_MODEL`
- `SUMMARIZATION_TRIGGER`
- `MAX_SUMMARY_OUTPUT`
- `MESSAGE_RETENTION_DAYS`
- `IMAGE_RETENTION_DAYS`
- `SCHEDULER_ENABLED`
- `MESSAGE_SEARCH_ENABLED`
- `TRANSCRIPTION_MODEL`
- `MAX_VOICE_DURATION_SECONDS`
- `TAVILY_API_KEY`
- `LOG_LEVEL`
- `LANGSMITH_TRACING`
- `LANGSMITH_ENDPOINT`
- `LANGSMITH_API_KEY`
- `LANGSMITH_PROJECT`

Important notes:

- `DEFAULT_MODEL` is only the seed value for a fresh database
- `config.py` validates the API key required by `DEFAULT_MODEL`
- The running bot may use a different reply model if `/model` has changed `active_model`
- `SUMMARY_MODEL` is the dedicated summarization model and is independent of `/model` / `active_model`
- `VISION_SUMMARY_MODEL` is the dedicated model that describes images on ingest; it is fixed and independent of `/model` and `SUMMARY_MODEL`. A missing provider key does not block startup — image persistence simply fails open.
- `SUMMARIZATION_TRIGGER` is the only threshold governing checkpoint size (measuring uncompacted conversation tokens, excluding rolling summary tokens), and is independent of `MAX_CONTEXT_TOKENS`, which bounds a single reply-model call. `MAX_SUMMARY_OUTPUT` must be less than `SUMMARIZATION_TRIGGER`
- `TRANSCRIPTION_MODEL` is the dedicated speech-to-text model for voice notes. It calls OpenAI's audio transcription endpoint directly and is deliberately *not* in `MODEL_PROVIDERS`; it is fixed and independent of `/model` and `SUMMARY_MODEL`
- `MAX_VOICE_DURATION_SECONDS` bounds transcription cost: a longer note is skipped before download and recorded as a bare `[voice]` marker
- `TAVILY_API_KEY` is optional; when blank, `tools.py` falls back to a DuckDuckGo-backed web search tool instead of Tavily
- `MESSAGE_RETENTION_DAYS` bounds only the `messages` audit table via `scripts/cleanup_retention.py`; it does not affect checkpoint state or `/stats` beyond changing which rows remain to aggregate. `0` disables the delete.
- `IMAGE_RETENTION_DAYS` bounds only the `images` table, via the same script. It is a separate knob from `MESSAGE_RETENTION_DAYS` despite the shared default, because image rows carry blobs and are the ones worth tightening under storage pressure. `0` disables the delete. Note the `VACUUM FULL` that follows a non-empty delete needs transient free space roughly equal to the table's current size, since the original is only dropped once the rewrite completes.

## Commands

All commands are main admin only (gated by `is_main_authorized_user()` in `handlers/`); granted users can chat with the bot but cannot run any command:

- `/clear`
- `/stats`
- `/version`
- `/grant <user_id>`
- `/revoke <user_id>`
- `/allowlist`
- `/openbot [on|off] [duration]`
- `/model [name]`
- `/personality [name]`
- `/help`

## Coding Style & Naming Conventions

- Target Python 3.12+ and keep code compatible with async patterns already used.
- Use 4-space indentation, `snake_case` for functions/variables, `PascalCase` for classes, and UPPER_CASE for constants.
- Prefer type hints (`str | None`, `list[dict]`) and short docstrings on public methods.
- Keep modules focused; avoid scattering shared logic (for example, centralize prompt construction in one helper).
- No formatter/linter is currently enforced; match existing style and keep imports and logging consistent.

## Testing Guidelines

Minimum validation before PR:

```bash
pip install -r requirements.txt -r requirements-dev.txt
python3 -m py_compile *.py
pytest tests/ -v
```

If Telegram credentials are available, verify:

- `/clear`
- `/stats`
- `/model`

For new pure logic (keyword parsing, prompt formatting, token trimming, model registry), add focused cases under `tests/` rather than broad refactors or integration harnesses.

## Commit & Pull Request Guidelines

- Follow the repository’s commit style: short, imperative subject lines (examples: `Fold list into /personality`, `Add VM auto-deploy workflow`, `Update db docs`).
- Keep commits scoped to one concern; avoid mixing feature work and cleanup.
- PRs should include:
  - What changed and why
  - Any env/config changes (for example `.env.example` updates)
  - Validation steps and observed results
  - Linked issue(s) when applicable

## Security & Configuration Tips

- Never commit secrets; use `.env` and keep `.env.example` as the template.
- Treat `DATABASE_URL`, `OPENAI_API_KEY`, and `TELEGRAM_BOT_TOKEN` as sensitive.
- Prefer least-privilege settings for deployment credentials and rotate keys if exposed.
