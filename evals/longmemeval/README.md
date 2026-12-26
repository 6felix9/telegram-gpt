# LongMemEval-S benchmark

Measures how well the bot remembers long chats, using
[LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) (MIT): histories of
about 100K tokens, each followed by one question.

Every setup gets the same histories, questions and model. Only the memory differs:

| Setup | What the model sees |
|---|---|
| `full_history` | every message |
| `recent_only` | the newest messages that fit the bot's normal context limit; no summary |
| `old_summary` | the bot before the summary fix: each summary replaces the last one unread |
| `rolling_summary` | the bot with the fix: messages go through its real compaction |
| `summary_search` | the same, plus the `search_messages` tool |

## Running it

Needs Python 3.12, local PostgreSQL binaries (`initdb`, `pg_ctl`) and
`SOCLAAS_API_KEY` / `SOCLAAS_BASE_URL` in `~/telegram-gpt/.env` (or the file
named by `SOCLAAS_ENV_FILE`). Each run starts and deletes its own temporary
database, and never uses the bot's.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
mkdir -p data && curl -L -o data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
.venv/bin/python run.py --name trial --split trial   # rerun to resume
.venv/bin/python score.py export --name trial
# grade judge/tasks_*.json into judge/grades_*.json
.venv/bin/python score.py report --name trial
```

`questions.json` fixes 100 test questions and 20 separate dev questions, both in
proportion to LongMemEval-S's question types. The trial uses five dev questions.

## Differences from the live bot

- User messages carry the session date, in every setup. The live bot's prompt
  history has no dates, and many questions depend on them.
- Web search, page fetch and image tools are off, so answers can only come from the chat.
- "Today" is the date each question was asked.
- Models run through SoCLaaS. Muse Glimmer cannot disable reasoning, so its
  summaries use low effort with 2,000 extra output tokens.
- Search covers the whole history. The live bot deletes messages after
  `MESSAGE_RETENTION_DAYS`.

## Grading

Answers are graded with LongMemEval's own prompts, shuffled and without the
model or setup name. The judge is Claude Sonnet, not the GPT-4o judge used in
the paper, so scores should not be compared directly with published ones.

The committed `trial` results predate the fix that carries the previous summary
into each new one, so their summary setups measure the older behaviour.
