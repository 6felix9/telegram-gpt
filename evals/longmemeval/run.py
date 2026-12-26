"""Replay LongMemEval-S histories through the bot's own Agent and answer the
questions under four memory setups. See README.md.

    python run.py --name trial --split trial
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ("deepseek-v4.1-flash", "muse-glimmer-1.5")
SETUPS = ("full_history", "recent_only", "old_summary", "rolling_summary", "summary_search")
# Setups that share work run one after another; the groups run in parallel.
GROUPS = (("full_history", "recent_only"), ("old_summary",), ("rolling_summary", "summary_search"))
SGT = timezone(timedelta(hours=8))
NEVER = 10**9
# Muse cannot turn reasoning off, and reasoning counts against the output cap,
# so its summaries get "low" effort plus headroom on top of the bot's cap.
SUMMARY_REASONING = {"muse-glimmer-1.5": ("low", 2000)}
KEY_FILE = Path(os.environ.get("SOCLAAS_ENV_FILE", Path.home() / "telegram-gpt" / ".env"))


@contextmanager
def temp_postgres():
    """A throwaway local cluster, so no run can touch a real database."""
    bindir = Path(shutil.which("initdb") or "/opt/homebrew/bin/initdb").parent
    env = {**os.environ, "LC_ALL": "en_US.UTF-8"}
    with tempfile.TemporaryDirectory() as tmp:
        port = 20000 + os.getpid() % 20000
        quiet = {"check": True, "stdout": subprocess.DEVNULL, "env": env}
        subprocess.run([bindir / "initdb", "-D", f"{tmp}/pg", "-U", "eval", "-A", "trust"], **quiet)
        subprocess.run([bindir / "pg_ctl", "-D", f"{tmp}/pg", "-l", f"{tmp}/log", "-w", "-o",
                        f"-p {port} -c listen_addresses=127.0.0.1 -c unix_socket_directories={tmp}",
                        "start"], **quiet)
        try:
            yield f"postgresql://eval@127.0.0.1:{port}/postgres"
        finally:
            subprocess.run([bindir / "pg_ctl", "-D", f"{tmp}/pg", "-m", "fast", "stop"], **quiet)


def set_environment(dsn: str) -> None:
    """Set every setting before importing config: its load_dotenv() would
    otherwise pick up the bot's real .env from a parent folder."""
    for line in KEY_FILE.read_text().splitlines():
        if m := re.match(r"(SOCLAAS_(?:API_KEY|BASE_URL))=(.*)", line.strip()):
            os.environ[m[1]] = m[2].strip().strip("\"'")
    os.environ.update(
        DATABASE_URL=dsn, TELEGRAM_BOT_TOKEN="eval", AUTHORIZED_USER_ID="1",
        OPENAI_API_KEY="unused", XAI_API_KEY="", GEMINI_API_KEY="", TAVILY_API_KEY="",
        LANGSMITH_API_KEY="", LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false",
        MESSAGE_SEARCH_ENABLED="true", SCHEDULER_ENABLED="", DEFAULT_MODEL="gpt-5.4-mini",
        SUMMARY_MODEL="gpt-5.6-luna",
        # Blank means "use the bot's default".
        MAX_CONTEXT_TOKENS="", MAX_OUTPUT_TOKENS="", SUMMARIZATION_TRIGGER="", MAX_SUMMARY_OUTPUT="",
    )


def parse_date(text: str) -> datetime:
    return datetime.strptime(re.sub(r" \(\w+\)", "", text), "%Y/%m/%d %H:%M").replace(tzinfo=SGT)


def flatten(item):
    """(sent_at, session date text, role, content) per turn, oldest first."""
    sessions = sorted(zip(item["haystack_dates"], item["haystack_sessions"]), key=lambda s: s[0])
    return [
        (parse_date(date) + timedelta(seconds=i), date, turn["role"], turn["content"])
        for date, session in sessions
        for i, turn in enumerate(session) if turn["content"].strip()
    ]


def forget_previous_summary(compactor):
    """The bot's behaviour from #68 until the fix: each summary covers only the
    messages since the last one, which it replaces unread."""
    from token_budget import _is_summary_message
    create = compactor.create_summary
    compactor.create_summary = lambda messages: create(
        [m for m in messages if not _is_summary_message(m)])


class Bench:
    def __init__(self, args, dsn):
        set_environment(dsn)
        subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT,
                       check=True, capture_output=True)
        sys.path.insert(0, str(ROOT))
        import agent as agent_module
        import tools
        from config import config
        from database import Database
        from langchain_core.rate_limiters import InMemoryRateLimiter
        from message_search import build_message_search_tool

        assert config.DATABASE_URL == dsn and "127.0.0.1" in dsn
        self.am, self.config, self.db = agent_module, config, Database(dsn)
        # Only the search tool, only where the setup calls for it: web access
        # would let the model answer from outside the chat.
        assert tools.build_tools(config, self.db)[-1].name == "search_messages"
        agent_module.build_tools = lambda cfg, db=None, **_: (
            [build_message_search_tool(db)] if cfg.MESSAGE_SEARCH_ENABLED else [])
        # Per key, shared by both models. The limit differs from the docs: check
        # GET https://soclaas-portal.comp.nus.edu.sg/api-key/budget.
        self.limiter = InMemoryRateLimiter(requests_per_second=args.rpm / 60, max_bucket_size=1)
        self.out = HERE / "results" / args.name
        (self.out / "state").mkdir(parents=True, exist_ok=True)
        self.answers = self.out / "answers.jsonl"
        self.done = {(r["model"], r["setup"], r["question_id"]) for r in self.rows()}
        self.compaction_failures: Counter = Counter()
        self.append_failures: list[str] = []
        logging.getLogger("agent").addHandler(self._log_handler())
        logging.getLogger("agent").propagate = False

    def _log_handler(self):
        bench = self

        class Handler(logging.Handler):
            def emit(self, record):
                text = record.getMessage()
                if m := re.search(r"compaction failed open thread=(\S+).*error_type=(\S+)", text):
                    bench.compaction_failures[m[1]] += 1
                elif "Failed to append" in text:
                    bench.append_failures.append(text)
        return Handler(level=logging.ERROR)

    def rows(self):
        return [json.loads(x) for x in self.answers.read_text().splitlines()] if self.answers.exists() else []

    def model(self, name, usage, *, summary=False):
        from langchain_core.callbacks import BaseCallbackHandler
        from langchain_openai import ChatOpenAI

        class Usage(BaseCallbackHandler):
            def on_llm_end(self, response, **_):
                u = response.generations[0][0].message.usage_metadata or {}
                usage["calls"] += 1
                usage["input"] += u.get("input_tokens", 0)
                usage["output"] += u.get("output_tokens", 0)

        # Same limits as the bot: summaries get no reasoning, replies a little.
        effort, headroom = SUMMARY_REASONING.get(name, ("none", 0)) if summary else ("low", 0)
        return ChatOpenAI(
            model=name, api_key=os.environ["SOCLAAS_API_KEY"],
            base_url=os.environ["SOCLAAS_BASE_URL"], timeout=240, max_retries=10,
            rate_limiter=self.limiter, callbacks=[Usage()],
            max_tokens=(self.config.MAX_SUMMARY_OUTPUT if summary else self.config.MAX_OUTPUT_TOKENS) + headroom,
            reasoning_effort=effort,
        )

    def agent(self, model_name, usage, summary_usage, setup, now=None):
        from langgraph.checkpoint.memory import InMemorySaver
        from prompt_builder import PromptBuilder

        cfg = {k: getattr(self.config, k) for k in dir(self.config) if k.isupper()}
        cfg["MESSAGE_SEARCH_ENABLED"] = setup == "summary_search"
        if setup in ("full_history", "recent_only"):
            cfg["SUMMARIZATION_TRIGGER"] = NEVER
        if setup == "full_history":
            cfg["MAX_CONTEXT_TOKENS"] = 1_000_000
        prompts = PromptBuilder(self.am.SYSTEM_PROMPT, self.am.SYSTEM_PROMPT_GROUP)
        if now:  # "today" is the day the question was asked
            prompts._current_time_iso = lambda: now.isoformat(timespec="seconds")
        bot = self.am.Agent(SimpleNamespace(**cfg), prompts, InMemorySaver(), "gpt-5.4-mini",
                            summary_model=self.model(model_name, summary_usage, summary=True), db=self.db)
        bot._compile(self.model(model_name, usage))
        if setup == "old_summary":
            forget_previous_summary(bot._compactor)
        bot._record_summary = bot._compactor.on_summary = lambda record: None
        return bot

    @staticmethod
    def messages(turns):
        """The bot's prompt history has no timestamps, so user turns carry the
        session date. Identical in every setup."""
        from langchain_core.messages import AIMessage, HumanMessage
        return [HumanMessage(f"[{date}] {text}") if role == "user" else AIMessage(text)
                for _, date, role, text in turns]

    async def summarised_state(self, model, item, turns, setup):
        """Feed the history one message at a time through the bot's own
        append_context_message, so its real compaction runs. Cached, because
        rolling_summary and summary_search start from the same state."""
        from langchain_core.messages import messages_from_dict, messages_to_dict
        qid = item["question_id"]
        prefix = "old__" if setup == "old_summary" else ""
        cache = self.out / "state" / f"{prefix}{model}__{qid}.json"
        if not cache.exists():
            usage: Counter = Counter()
            thread, started = f"{prefix}{model}/{qid}", time.time()
            bot = self.agent(model, Counter(), usage, setup)
            for message in self.messages(turns):
                await bot.append_context_message(thread, message)
                if self.append_failures:
                    raise RuntimeError(self.append_failures[0])
            state = bot._graph.get_state(bot._config_for(thread)).values["messages"]
            cache.write_text(json.dumps({
                "messages": messages_to_dict(state), "summary_usage": usage,
                "failed_compactions": self.compaction_failures[thread],
                "summary_seconds": round(time.time() - started, 1)}))
        saved = json.loads(cache.read_text())
        return messages_from_dict(saved.pop("messages")), saved

    def store(self, chat_id, turns):
        """Rows as the live bot writes them: raw text, naive UTC timestamps."""
        from psycopg2.extras import execute_values
        rows = [(chat_id, role, text.replace("\x00", ""), at.astimezone(timezone.utc).replace(tzinfo=None))
                for at, _, role, text in turns]
        with self.db._conn.connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM messages WHERE chat_id = %s", (chat_id,))
            execute_values(cur, "INSERT INTO messages (chat_id, role, content, timestamp) VALUES %s", rows)

    async def answer(self, model, setup, item, turns):
        from langchain_core.messages import HumanMessage
        qid = item["question_id"]
        if (model, setup, qid) in self.done:
            return
        info = {}
        if setup not in ("full_history", "recent_only"):
            history, info = await self.summarised_state(model, item, turns, setup)
        else:
            history = self.messages(turns)
        thread = f"{model}/{qid}/{setup}"
        if setup == "summary_search":
            await asyncio.to_thread(self.store, thread, turns)
        usage, late_summary = Counter(), Counter()
        now = parse_date(item["question_date"])
        bot = self.agent(model, usage, late_summary, setup, now)
        await asyncio.to_thread(bot._graph.update_state, bot._config_for(thread), {"messages": history})
        started = time.time()
        text = await bot.run(thread, HumanMessage(item["question"]), False, user_id=1)
        state = bot._graph.get_state(bot._config_for(thread)).values["messages"]
        row = {
            "model": model, "setup": setup, "question_id": qid, "hypothesis": text,
            "input_tokens": usage["input"], "output_tokens": usage["output"], "calls": usage["calls"],
            "searches": [c["args"] for m in state for c in getattr(m, "tool_calls", None) or []],
            "seconds": round(time.time() - started, 1), "late_summary_usage": late_summary, **info,
        }
        with self.answers.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def question(self, model, setups, item, gate):
        async with gate:
            turns = flatten(item)
            # Summary first, so summary_search reuses its cached state.
            for setup in setups:
                try:
                    await self.answer(model, setup, item, turns)
                    print(f"{time.strftime('%H:%M:%S')} ok {model} {setup} {item['question_id']}", flush=True)
                except Exception as exc:
                    self.failed += 1
                    print(f"FAILED {model} {setup} {item['question_id']}: "
                          f"{type(exc).__name__}: {str(exc)[:300]}", flush=True)

    async def main(self, args, items):
        self.failed = 0
        # Nearly all time is spent waiting on the model, in threads.
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(args.parallel * 2))
        gate = asyncio.Semaphore(args.parallel)
        await asyncio.gather(*[
            self.question(m, [s for s in group if s in args.setups], i, gate)
            for i in items for m in args.models for group in GROUPS])
        total = len(items) * len(args.models) * len(args.setups)
        print(f"done: {len(self.rows())} answers saved, {self.failed} of {total} failed; "
              "rerun the same command to retry failures")
        return self.failed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="results folder; rerun with the same name to resume")
    p.add_argument("--split", choices=("trial", "dev", "test"), required=True)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--setups", nargs="+", choices=SETUPS, default=list(SETUPS))
    p.add_argument("--parallel", type=int, default=9)
    p.add_argument("--rpm", type=int, default=27)
    args = p.parse_args()
    chosen = json.loads((HERE / "questions.json").read_text())[args.split]
    ids = set(chosen if isinstance(chosen, list) else [q for v in chosen.values() for q in v])
    items = [i for i in json.loads((HERE / "data" / "longmemeval_s_cleaned.json").read_text())
             if i["question_id"] in ids]
    assert len(items) == len(ids)
    with temp_postgres() as dsn:
        bench = Bench(args, dsn)
        try:
            failed = asyncio.run(bench.main(args, items))
        finally:
            bench.db.close()
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
