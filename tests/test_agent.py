"""Agent: fake-model tool invocation, key-missing handling, error mapping."""
import asyncio
import itertools
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

import agent as agent_mod
from prompt_builder import PromptBuilder
from conversation_summary import SUMMARY_HEADING

# GenericFakeChatModel (langchain-core 1.4.8) does not implement bind_tools, but
# create_agent binds the tool set to the model at compile time. A no-op
# bind_tools that returns self lets the fake replay its queued messages
# (including tool_calls) through the real compiled graph without a live API.
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel


class _FakeChat(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class _SummaryFakeChat(_FakeChat):
    calls: int = 0
    fail: bool = False

    def invoke(self, *args, **kwargs):
        self.calls += 1
        if self.fail:
            raise TimeoutError("summary unavailable")
        return super().invoke(*args, **kwargs)


class _CapturingFakeChat(_FakeChat):
    """Records each invoke's input message list for mid-retry assertions."""

    # GenericFakeChatModel is a pydantic model — use object.__setattr__ for
    # non-field instance state (same constraint that forces _SummaryFakeChat
    # to declare calls/fail as annotated class attributes).
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "seen_message_batches", [])

    def invoke(self, input, *args, **kwargs):
        # GenericFakeChatModel accepts a list of messages or a prompt value;
        # normalize to a flat list so callers can assert on message types.
        if isinstance(input, list):
            self.seen_message_batches.append(list(input))
        elif hasattr(input, "to_messages"):
            self.seen_message_batches.append(list(input.to_messages()))
        else:
            self.seen_message_batches.append([input])
        return super().invoke(input, *args, **kwargs)


class _Cfg:
    OPENAI_API_KEY = "o"
    XAI_API_KEY = ""            # xAI key intentionally missing
    GEMINI_API_KEY = ""
    TAVILY_API_KEY = ""
    SCHEDULER_ENABLED = False
    MESSAGE_SEARCH_ENABLED = False
    MODEL_TIMEOUT = 60
    MAX_CONTEXT_TOKENS = 16000
    MAX_OUTPUT_TOKENS = 2048
    SUMMARY_MODEL = "gpt-5.6-luna"
    VISION_SUMMARY_MODEL = "gpt-4.1-mini"
    SUMMARIZATION_TRIGGER = 10000
    MAX_SUMMARY_OUTPUT = 1000


def _prompt_builder():
    return PromptBuilder(default_private_prompt="PRIVATE", default_group_prompt="GROUP")


def _agent_with_fake(fake_model, summary_model=None, config=_Cfg, db=None):
    """Build an Agent with fake reply and summary models over real graph state."""
    if summary_model is None:
        summary_model = _FakeChat(messages=iter([]))
    a = agent_mod.Agent(
        config=config,
        prompt_builder=_prompt_builder(),
        checkpointer=InMemorySaver(),
        model_name="gpt-5.4",
        summary_model=summary_model,
        db=db,
    )
    a._compile(fake_model)
    return a


def test_run_returns_final_text():
    fake = _FakeChat(messages=iter([AIMessage(content="hi there")]))
    a = _agent_with_fake(fake)
    out = asyncio.run(a.run("chat-1", HumanMessage(content="hello"), is_group=False))
    assert out == "hi there"


def test_passive_checkpoint_write_does_not_block_event_loop():
    """Passive checkpoint persistence must not stall unrelated async work."""
    a = _agent_with_fake(_FakeChat(messages=iter([])))

    class _BlockingGraph:
        def get_state(self, config):
            return SimpleNamespace(values={"messages": []})

        def update_state(self, config, values):
            time.sleep(0.08)

    a._graph = _BlockingGraph()

    async def run_test():
        started = time.perf_counter()
        write_task = asyncio.create_task(
            a.append_context_message("non-blocking", HumanMessage(content="hello"))
        )
        await asyncio.sleep(0.01)
        elapsed_before_loop_resumed = time.perf_counter() - started
        await write_task
        return elapsed_before_loop_resumed

    assert asyncio.run(run_test()) < 0.04


def test_concurrent_passive_writes_for_one_chat_keep_arrival_order():
    a = _agent_with_fake(_FakeChat(messages=iter([])))

    class _OrderingGraph:
        def __init__(self):
            self.contents = []

        def get_state(self, config):
            return SimpleNamespace(values={"messages": []})

        def update_state(self, config, values):
            message = values["messages"][0]
            if message.content == "first":
                time.sleep(0.05)
            self.contents.append(message.content)

    graph = _OrderingGraph()
    a._graph = graph

    async def run_test():
        first = asyncio.create_task(
            a.append_context_message("ordered", HumanMessage(content="first"))
        )
        await asyncio.sleep(0)
        second = asyncio.create_task(
            a.append_context_message("ordered", HumanMessage(content="second"))
        )
        await asyncio.gather(first, second)

    asyncio.run(run_test())
    assert graph.contents == ["first", "second"]


def test_run_flattens_block_list_content():
    # Gemini 3.x models return AIMessage.content as a list of content blocks
    # (e.g. [{"type": "text", "text": "..."}]) instead of a plain string.
    fake = _FakeChat(messages=iter([
        AIMessage(content=[{"type": "text", "text": "hi there"}])
    ]))
    a = _agent_with_fake(fake)
    out = asyncio.run(a.run("chat-2", HumanMessage(content="hello"), is_group=False))
    assert out == "hi there"


def test_run_retries_on_empty_response_then_succeeds():
    # First attempt returns a reasoning-only block (no visible text, as OpenAI's
    # Responses API can return when reasoning exhausts the output budget);
    # second attempt succeeds.
    fake = _FakeChat(messages=iter([
        AIMessage(content=[{"type": "reasoning", "summary": []}]),
        AIMessage(content="finally answered"),
    ]))
    a = _agent_with_fake(fake)
    out = asyncio.run(a.run("chat-empty-retry", HumanMessage(content="hello"), is_group=False))
    assert out == "finally answered"
    state = a._graph.get_state(a._config_for("chat-empty-retry"))
    ai_messages = [m for m in state.values["messages"] if isinstance(m, AIMessage)]
    assert len(ai_messages) == 1
    assert ai_messages[0].content == "finally answered"


def test_run_raises_completion_error_after_exhausting_empty_retries():
    fake = _FakeChat(messages=iter([
        AIMessage(content=[{"type": "reasoning", "summary": []}]),
        AIMessage(content=[{"type": "reasoning", "summary": []}]),
        AIMessage(content=[{"type": "reasoning", "summary": []}]),
    ]))
    a = _agent_with_fake(fake)
    with pytest.raises(agent_mod.CompletionError):
        asyncio.run(a.run("chat-empty-exhausted", HumanMessage(content="hello"), is_group=False))
    state = a._graph.get_state(a._config_for("chat-empty-exhausted"))
    assert not any(isinstance(m, AIMessage) for m in state.values["messages"])


def test_retry_does_not_resend_empty_reply_to_model():
    # Proof that empty AI turns are pruned *before* the next invoke, not only
    # in finally: the second model call must not see the prior empty AIMessage.
    fake = _CapturingFakeChat(messages=iter([
        AIMessage(content=[{"type": "reasoning", "summary": []}]),
        AIMessage(content="finally answered"),
    ]))
    a = _agent_with_fake(fake)
    asyncio.run(a.run("chat-retry-clean", HumanMessage(content="hello"), is_group=False))

    assert len(fake.seen_message_batches) == 2
    second_call_messages = fake.seen_message_batches[1]
    assert not any(isinstance(m, AIMessage) for m in second_call_messages)


def test_missing_provider_key_raises_completion_error():
    a = agent_mod.Agent(
        config=_Cfg, prompt_builder=_prompt_builder(),
        checkpointer=InMemorySaver(), model_name="gpt-5.4",
    )
    a.set_model("grok-4-1-fast-reasoning")  # xAI key blank -> uncompiled
    with pytest.raises(agent_mod.CompletionError) as exc:
        asyncio.run(a.run("chat-1", HumanMessage(content="hi"), is_group=False))
    assert "xAI" in exc.value.user_message


def test_agent_invokes_a_tool_then_answers(monkeypatch):
    # First model turn asks to call fetch_url; second turn answers. fetch_url is
    # the real tool from tools.py, so stub its underlying httpx.get to avoid a
    # live network call (would otherwise hit https://example.com for real).
    class _FakeResponse:
        text = "fake page content"

        def raise_for_status(self):
            return None

    monkeypatch.setattr("tools.httpx.get", lambda *a, **k: _FakeResponse())

    fake = _FakeChat(messages=iter([
        AIMessage(content="", tool_calls=[
            {"name": "fetch_url", "args": {"url": "https://example.com"}, "id": "c1"}]),
        AIMessage(content="done"),
    ]))
    a = _agent_with_fake(fake)
    out = asyncio.run(a.run("chat-tool", HumanMessage(content="read example.com"),
                            is_group=False))
    assert out == "done"


class _SmallSummaryCfg(_Cfg):
    SUMMARIZATION_TRIGGER = 40
    MAX_SUMMARY_OUTPUT = 16
    MAX_CONTEXT_TOKENS = 200
    MAX_OUTPUT_TOKENS = 50


def _summaries(agent_obj, chat_id):
    state = agent_obj._graph.get_state(agent_obj._config_for(chat_id))
    return [
        message
        for message in state.values["messages"]
        if str(message.content).startswith(SUMMARY_HEADING)
    ]


def test_triggered_run_compacts_before_the_reply():
    summary_model = _FakeChat(
        messages=itertools.cycle([AIMessage(content="Alice prefers window seats.")])
    )
    reply_model = _FakeChat(messages=iter([AIMessage(content="noted")]))
    a = _agent_with_fake(reply_model, summary_model, _SmallSummaryCfg)
    for index in range(4):
        asyncio.run(a.append_context_message(
            "summary-chat",
            HumanMessage(content=f"[Alice]: old context {index} " + "word " * 8),
        ))

    out = asyncio.run(
        a.run("summary-chat", HumanMessage(content="chatgpt remember that"), True)
    )
    summaries = _summaries(a, "summary-chat")

    assert out == "noted"
    assert len(summaries) == 1
    assert "window seats" in summaries[0].content
    # The triggering message is appended AFTER compaction, so it survives raw.
    state = a._graph.get_state(a._config_for("summary-chat"))
    contents = [str(m.content) for m in state.values["messages"]]
    assert any("chatgpt remember that" in c for c in contents)
    assert state.values["messages"][-1].content == "noted"


def test_compacted_state_holds_only_summary_and_last_exchange():
    summary_model = _FakeChat(
        messages=itertools.cycle([AIMessage(content="rolling summary")])
    )
    reply_model = _FakeChat(messages=iter([AIMessage(content="ok")]))
    a = _agent_with_fake(reply_model, summary_model, _SmallSummaryCfg)
    for index in range(6):
        asyncio.run(a.append_context_message(
            "wipe-chat",
            HumanMessage(content=f"context {index} " + "word " * 8),
        ))

    state = a._graph.get_state(a._config_for("wipe-chat"))
    contents = [str(m.content) for m in state.values["messages"]]

    # Everything before the last exchange is gone; the summary leads the state.
    assert contents[0].startswith(SUMMARY_HEADING)
    assert not any("context 0" in c for c in contents)


def test_later_compaction_replaces_previous_summary():
    summary_model = _FakeChat(
        messages=itertools.cycle([AIMessage(content="rolling summary")])
    )
    reply_model = _FakeChat(
        messages=iter([AIMessage(content="reply one"), AIMessage(content="reply two")])
    )
    a = _agent_with_fake(reply_model, summary_model, _SmallSummaryCfg)
    for index in range(4):
        asyncio.run(a.append_context_message(
            "rolling-chat",
            HumanMessage(content=f"first batch {index} " + "word " * 8),
        ))
    asyncio.run(a.run("rolling-chat", HumanMessage(content="first trigger"), False))
    for index in range(4):
        asyncio.run(a.append_context_message(
            "rolling-chat",
            HumanMessage(content=f"second batch {index} " + "word " * 8),
        ))
    asyncio.run(a.run("rolling-chat", HumanMessage(content="second trigger"), False))

    summaries = _summaries(a, "rolling-chat")
    assert len(summaries) == 1


def test_passive_append_compacts_when_over_threshold():
    summary_model = _SummaryFakeChat(
        messages=itertools.cycle([AIMessage(content="passive summary")])
    )
    a = _agent_with_fake(
        _FakeChat(messages=iter([])), summary_model, _SmallSummaryCfg
    )

    for index in range(5):
        asyncio.run(a.append_context_message(
            "passive-chat",
            HumanMessage(content=f"passive {index} " + "word " * 8),
        ))

    assert summary_model.calls >= 1
    assert len(_summaries(a, "passive-chat")) == 1


def test_passive_append_below_threshold_does_not_call_summary_model():
    summary_model = _SummaryFakeChat(
        messages=iter([AIMessage(content="must not be consumed")])
    )
    a = _agent_with_fake(
        _FakeChat(messages=iter([])), summary_model, _SmallSummaryCfg
    )

    asyncio.run(a.append_context_message(
        "small-chat", HumanMessage(content="hi")
    ))

    assert summary_model.calls == 0


def test_compaction_failure_does_not_block_passive_append():
    summary_model = _SummaryFakeChat(messages=iter([]), fail=True)
    a = _agent_with_fake(
        _FakeChat(messages=iter([])), summary_model, _SmallSummaryCfg
    )

    for index in range(5):
        asyncio.run(a.append_context_message(
            "passive-failure-chat",
            HumanMessage(content=f"context {index} " + "word " * 8),
        ))

    state = a._graph.get_state(a._config_for("passive-failure-chat"))
    assert len(state.values["messages"]) == 5


def test_summary_failure_does_not_block_reply():
    summary_model = _SummaryFakeChat(messages=iter([]), fail=True)
    a = _agent_with_fake(
        _FakeChat(messages=iter([AIMessage(content="fallback reply")])),
        summary_model,
        _SmallSummaryCfg,
    )
    for index in range(4):
        asyncio.run(a.append_context_message(
            "failure-chat",
            HumanMessage(content=f"context {index} " + "word " * 8),
        ))

    out = asyncio.run(
        a.run("failure-chat", HumanMessage(content="trigger"), False)
    )

    assert out == "fallback reply"


def test_clear_thread_removes_summary_and_recent_state():
    a = _agent_with_fake(
        _FakeChat(messages=iter([AIMessage(content="reply")])),
        _FakeChat(messages=itertools.cycle([AIMessage(content="summary")])),
        _SmallSummaryCfg,
    )
    for index in range(4):
        asyncio.run(a.append_context_message(
            "clear-chat",
            HumanMessage(content=f"context {index} " + "word " * 8),
        ))
    asyncio.run(a.run("clear-chat", HumanMessage(content="trigger"), False))

    a.clear_thread("clear-chat")
    state = a._graph.get_state(a._config_for("clear-chat"))

    assert not state.values


def test_set_model_does_not_replace_dedicated_summary_model(monkeypatch):
    summary_model = _FakeChat(messages=iter([]))
    a = _agent_with_fake(
        _FakeChat(messages=iter([])),
        summary_model,
    )
    monkeypatch.setattr(
        agent_mod,
        "init_chat_model",
        lambda *args, **kwargs: _FakeChat(messages=iter([])),
    )

    a.set_model("gpt-5.4-mini")

    assert a._summary_model is summary_model
    assert a._compactor.model is summary_model


def test_compaction_records_audit_after_checkpoint_update():
    summary_model = _FakeChat(
        messages=itertools.cycle([AIMessage(content="Alice prefers window seats.")])
    )
    reply_model = _FakeChat(messages=iter([AIMessage(content="noted")]))
    fake_db = Mock()
    a = _agent_with_fake(reply_model, summary_model, _SmallSummaryCfg, db=fake_db)

    def assert_summary_was_checkpointed(**kwargs):
        summaries = _summaries(a, "audit-chat")
        assert len(summaries) == 1
        assert kwargs["summary_text"] in summaries[0].content

    fake_db.record_conversation_summary.side_effect = assert_summary_was_checkpointed
    for index in range(4):
        asyncio.run(a.append_context_message(
            "audit-chat",
            HumanMessage(content=f"[Alice]: old context {index} " + "word " * 8),
        ))
    out = asyncio.run(
        a.run("audit-chat", HumanMessage(content="chatgpt remember that"), True)
    )

    assert out == "noted"
    # Compaction fires on every update that is over threshold, so the count is a
    # property of the fixture, not a contract. What matters is that each audit
    # row is written only after its summary is already in checkpoint state
    # (asserted in the side effect above) and carries the right fields.
    assert fake_db.record_conversation_summary.call_count >= 1
    kwargs = fake_db.record_conversation_summary.call_args.kwargs
    assert kwargs["chat_id"] == "audit-chat"
    assert kwargs["summary_model"] == _SmallSummaryCfg.SUMMARY_MODEL
    assert "window seats" in kwargs["summary_text"]


def test_audit_write_failure_does_not_block_reply():
    summary_model = _FakeChat(
        messages=itertools.cycle([AIMessage(content="Bob prefers aisle seats.")])
    )
    reply_model = _FakeChat(messages=iter([AIMessage(content="ok")]))
    fake_db = Mock()
    fake_db.record_conversation_summary.side_effect = RuntimeError("db down")
    a = _agent_with_fake(reply_model, summary_model, _SmallSummaryCfg, db=fake_db)
    for index in range(4):
        asyncio.run(a.append_context_message(
            "audit-failure-chat",
            HumanMessage(content=f"[Bob]: old context {index} " + "word " * 8),
        ))

    out = asyncio.run(
        a.run("audit-failure-chat", HumanMessage(content="chatgpt remember that"), True)
    )

    assert out == "ok"


# --- Vision summary model builders (Task 2) ---------------------------------

class _CfgVision:
    VISION_SUMMARY_MODEL = "gpt-4.1-mini"
    OPENAI_API_KEY = ""
    XAI_API_KEY = ""
    GEMINI_API_KEY = ""
    MODEL_TIMEOUT = 60


def test_make_vision_summary_model_rejects_unsupported():
    cfg = _CfgVision()
    cfg.VISION_SUMMARY_MODEL = "not-a-real-model"
    with pytest.raises(ValueError):
        agent_mod.make_vision_summary_model(cfg)


def test_build_vision_model_fail_open_on_missing_key():
    # Supported model but no provider key -> None, no exception.
    assert agent_mod._build_vision_model(_CfgVision()) is None


# --- Agent.persist_image (Task 6) -------------------------------------------

def test_image_marker_with_and_without_caption():
    assert agent_mod._image_marker(5, None, "a cat") == "[image #5] a cat"
    assert agent_mod._image_marker(5, "pets", "a cat") == "[image #5] pets — a cat"


def _agent_for_persist(vision_model, db, graph):
    a = agent_mod.Agent.__new__(agent_mod.Agent)
    a._vision_summary_model = vision_model
    a._db = db
    a._graph = graph
    a._context_locks = {}
    a._compactor = SimpleNamespace(plan=lambda *args, **kwargs: None)
    if not hasattr(graph, "get_state"):
        graph.get_state = Mock(return_value=SimpleNamespace(values={"messages": []}))
    return a


def test_persist_image_stores_and_rewrites_checkpoint(monkeypatch):
    monkeypatch.setattr(agent_mod, "make_image_summary", lambda m, url: "A tabby cat.")
    db = _persist_db()
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=object(), db=db, graph=graph)

    asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption="pets", telegram_message_id=9,
    ))

    db.save_image.assert_called_once()
    _, kwargs = db.save_image.call_args
    assert kwargs["summary"] == "A tabby cat."
    assert kwargs["chat_id"] == "123"
    graph.update_state.assert_called_once()
    _, rewrite = graph.update_state.call_args[0]
    rewritten = rewrite["messages"][0]
    assert rewritten.id == "mid-1"
    assert rewritten.content == "[image #77] pets — A tabby cat."


def test_persist_image_compacts_before_writing_marker(monkeypatch):
    # Passive photo ingest is persist_image's only checkpoint write, so it must
    # compact itself rather than relying on run()/append_context_message().
    monkeypatch.setattr(agent_mod, "make_image_summary", lambda m, url: "A tabby cat.")
    db = _persist_db()
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=object(), db=db, graph=graph)
    calls = []
    a._compactor = SimpleNamespace(plan=lambda *args, **kwargs: calls.append("planned") or None)

    asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption="pets", telegram_message_id=9,
    ))

    assert calls == ["planned"]


def test_persist_image_returns_saved_id(monkeypatch):
    monkeypatch.setattr(agent_mod, "make_image_summary", lambda m, url: "A tabby cat.")
    db = _persist_db()
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=object(), db=db, graph=graph)

    image_id = asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption="pets", telegram_message_id=9,
    ))

    assert image_id == 77


def test_persist_image_group_marker_keeps_sender_prefix(monkeypatch):
    monkeypatch.setattr(agent_mod, "make_image_summary", lambda m, url: "A tabby cat.")
    db = _persist_db()
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=object(), db=db, graph=graph)

    asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption="pets", telegram_message_id=9,
        is_group=True, sender_name="Alice",
    ))

    _, rewrite = graph.update_state.call_args[0]
    rewritten = rewrite["messages"][0]
    assert rewritten.content == "[Alice]: [image #77] pets — A tabby cat."


def test_persist_image_fail_open_when_no_vision_model():
    db = SimpleNamespace(save_image=Mock())
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=None, db=db, graph=graph)
    asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption=None, telegram_message_id=9,
    ))
    db.save_image.assert_not_called()
    graph.update_state.assert_not_called()


def test_persist_image_fail_open_on_empty_summary(monkeypatch):
    monkeypatch.setattr(agent_mod, "make_image_summary", lambda m, url: "   ")
    db = SimpleNamespace(save_image=Mock())
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=object(), db=db, graph=graph)
    asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption=None, telegram_message_id=9,
    ))
    db.save_image.assert_not_called()
    graph.update_state.assert_not_called()


# --- persist_image audit-row backfill ---------------------------------------

def _persist_db(image_id=77):
    return SimpleNamespace(
        save_image=Mock(return_value=image_id),
        update_message_content=Mock(return_value=True),
    )


def test_persist_image_backfills_audit_row_with_id_and_summary(monkeypatch):
    monkeypatch.setattr(agent_mod, "make_image_summary", lambda m, url: "A tabby cat.")
    db = _persist_db()
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=object(), db=db, graph=graph)

    asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption="pets", telegram_message_id=9,
    ))

    db.update_message_content.assert_called_once()
    kwargs = db.update_message_content.call_args.kwargs
    assert kwargs["chat_id"] == "123"
    assert kwargs["message_id"] == 9
    assert kwargs["content"] == "[image #77] pets — A tabby cat."
    assert kwargs["token_count"] > 0


def test_persist_image_audit_row_omits_group_sender_prefix(monkeypatch):
    # The audit table carries sender_name in its own column, so the stored
    # content stays unprefixed even though the checkpoint marker is prefixed.
    monkeypatch.setattr(agent_mod, "make_image_summary", lambda m, url: "A tabby cat.")
    db = _persist_db()
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=object(), db=db, graph=graph)

    asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption="pets", telegram_message_id=9,
        is_group=True, sender_name="Alice",
    ))

    assert db.update_message_content.call_args.kwargs["content"] == (
        "[image #77] pets — A tabby cat."
    )
    _, rewrite = graph.update_state.call_args[0]
    assert rewrite["messages"][0].content == "[Alice]: [image #77] pets — A tabby cat."


def test_persist_image_skips_audit_backfill_without_telegram_message_id(monkeypatch):
    monkeypatch.setattr(agent_mod, "make_image_summary", lambda m, url: "A tabby cat.")
    db = _persist_db()
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=object(), db=db, graph=graph)

    asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption=None, telegram_message_id=None,
    ))

    db.update_message_content.assert_not_called()
    graph.update_state.assert_called_once()


def test_persist_image_audit_backfill_failure_keeps_checkpoint_and_id(monkeypatch):
    monkeypatch.setattr(agent_mod, "make_image_summary", lambda m, url: "A tabby cat.")
    db = _persist_db()
    db.update_message_content.side_effect = RuntimeError("db down")
    graph = SimpleNamespace(update_state=Mock())
    a = _agent_for_persist(vision_model=object(), db=db, graph=graph)

    image_id = asyncio.run(a.persist_image(
        chat_id="123", image_message_id="mid-1",
        image_data_url="data:image/jpeg;base64,AAAA",
        mime_type="image/jpeg", caption=None, telegram_message_id=9,
    ))

    assert image_id == 77
    graph.update_state.assert_called_once()


def test_context_middleware_runs_last_so_its_message_survives_trimming():
    a = _agent_with_fake(_FakeChat(messages=iter([])))
    # Order matters: the dynamic prompt is outermost, the context block innermost.
    # Compaction is no longer middleware at all — it runs before graph entry.
    assert len(a._middleware) == 3
    assert a._middleware[-1].name == "add_context"
    assert not hasattr(a, "_summary_middleware")


def test_system_prompt_names_the_bound_tools():
    fake = _CapturingFakeChat(messages=iter([AIMessage(content="ok")]))
    a = _agent_with_fake(fake)
    asyncio.run(a.run("chat-tools", HumanMessage(content="hello"), is_group=False))

    system = fake.seen_message_batches[0][0]
    assert system.type == "system"
    assert "## Tools" in system.content
    for name in ("web_search", "fetch_url"):
        assert name in system.content


def test_context_message_is_appended_after_history_and_not_persisted():
    fake = _CapturingFakeChat(messages=iter([AIMessage(content="ok")]))
    a = _agent_with_fake(fake)
    asyncio.run(a.run(
        "chat-ctx", HumanMessage(content="hello"), is_group=False,
        reply_context=("Alice", "earlier note"),
    ))

    sent = fake.seen_message_batches[0]
    assert "## Current context" in sent[-1].content
    assert "earlier note" in sent[-1].content
    # The ephemeral block must not reach the checkpoint.
    state = a._graph.get_state(a._config_for("chat-ctx"))
    assert not any(
        "## Current context" in str(m.content) for m in state.values["messages"]
    )


def test_tool_names_handles_objects_and_schema_dicts():
    tools = [
        SimpleNamespace(name="web_search"),
        {"name": "raw_dict_tool"},
        {"function": {"name": "openai_style_tool"}},
        {"unnamed": True},
    ]
    assert agent_mod._tool_names(tools) == [
        "web_search", "raw_dict_tool", "openai_style_tool",
    ]
    assert agent_mod._tool_names(None) == []


def test_agent_context_carries_the_caller_user_id():
    """Tools read the caller off runtime.context; scheduling needs created_by."""
    from agent import AgentContext

    ctx = AgentContext(is_group=True, thread_id="123", user_id=55)
    assert ctx.user_id == 55


def test_agent_context_user_id_defaults_to_none():
    from agent import AgentContext

    assert AgentContext().user_id is None


def _agent_for_lock(graph):
    """Minimal Agent for exercising run()'s per-chat serialization."""
    a = agent_mod.Agent.__new__(agent_mod.Agent)
    a._graph = graph
    a._context_locks = {}
    a._compactor = SimpleNamespace(plan=lambda *args, **kwargs: None)

    async def _noop_compact(chat_id):
        return None

    a._compact_if_needed = _noop_compact
    return a


def test_run_serializes_concurrent_turns_for_the_same_chat():
    """The scheduled runner shares a thread_id with live handlers, so two
    turns must never mutate one chat's checkpoint state at the same time."""
    events = []

    def _invoke(_state, **kwargs):
        turn = kwargs["context"].user_id
        events.append(f"enter-{turn}")
        time.sleep(0.05)
        events.append(f"exit-{turn}")
        return {"messages": [AIMessage(content=f"reply-{turn}")]}

    a = _agent_for_lock(SimpleNamespace(invoke=_invoke))

    async def _both():
        return await asyncio.gather(
            a.run("chat-1", HumanMessage(content="a"), is_group=False, user_id=1),
            a.run("chat-1", HumanMessage(content="b"), is_group=False, user_id=2),
        )

    asyncio.run(_both())

    # Each turn's enter/exit pair must be adjacent; interleaving means a race.
    assert events in (
        ["enter-1", "exit-1", "enter-2", "exit-2"],
        ["enter-2", "exit-2", "enter-1", "exit-1"],
    ), events


def test_run_does_not_serialize_across_different_chats():
    """The lock is per chat: unrelated chats must still overlap."""
    active = []
    peak = []

    def _invoke(_state, **kwargs):
        active.append(1)
        peak.append(len(active))
        time.sleep(0.05)
        active.pop()
        return {"messages": [AIMessage(content="reply")]}

    a = _agent_for_lock(SimpleNamespace(invoke=_invoke))

    async def _both():
        return await asyncio.gather(
            a.run("chat-1", HumanMessage(content="a"), is_group=False),
            a.run("chat-2", HumanMessage(content="b"), is_group=False),
        )

    asyncio.run(_both())

    assert max(peak) == 2, peak
