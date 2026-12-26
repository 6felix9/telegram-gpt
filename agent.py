"""LangChain agent: model resolution, middleware, tools wiring, and the
Telegram-facing entry point. Replaces openai_client.py and token_manager.py."""
from __future__ import annotations

import asyncio
import base64
import logging
import time
import weakref
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, wrap_model_call
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage, RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from conversation_summary import (
    CompactionPlan,
    ConversationCompactor,
    SummaryAuditRecord,
)
from image_store import make_image_summary
from prompt_builder import PromptBuilder
from tools import build_tools
from model_registry import (
    MODEL_PROVIDERS,
    PROVIDER_LABEL,
    REASONING_EFFORT_LOW,
    resolve_model,
    provider_api_key,
)
from token_budget import (
    _message_text,
    count_tokens,
    count_message_tokens,
    trim_messages,
    make_trim_middleware,
)

logger = logging.getLogger(__name__)


# Persona only. PromptBuilder assembles the final system prompt as:
#
#     <persona>  ->  ## Tools  ->  ## Conventions
#
# and appends a ## Current context message after the history. The two generated
# sections are always present, so transport rules (no Markdown, [Name]:
# prefixes, [image #N] markers) live there rather than here.
#
# WRITING A /personality PROMPT (group chats only — private always uses
# SYSTEM_PROMPT below):
#
# A personality row replaces this whole persona string. It does NOT replace the
# Tools or Conventions sections, and it cannot override them — they come after
# it, and the model resolves conflicts in favour of the later, more specific
# text. So:
#
#   Do not restate  - formatting rules (Markdown is already banned)
#                   - what tools exist or when to use them
#                   - the [Name]: message format or [image #N] markers
#                   - the date, or who is being replied to (## Current context
#                     supplies these fresh on every call)
#
#   Do supply       - identity and voice
#                   - verbosity, since "be direct and concise" below is gone
#                   - "Never discuss which model or provider you are", which is
#                     also gone once this string is replaced
#                   - multi-participant awareness (personality is group-only
#                     and is a single global setting, never per-chat)
#
# Avoid ## headers inside a personality prompt: they would sit alongside the
# real generated sections. Prefer expressing a "dramatic" persona through word
# choice, since asterisks and headers are stripped by the Conventions rule.
SYSTEM_PROMPT = """You are Tze Foong's Assistant, an AI helper in Telegram.

Key behaviors:
- Be direct and concise - no unnecessary preambles
- Provide clear, helpful responses
- Never discuss which model or provider you are
- Respond naturally as a personal assistant"""

SYSTEM_PROMPT_GROUP = """You are Tze Foong's Assistant, an AI helper in Telegram group chats.

Key behaviors:
- Be direct and concise - no unnecessary preambles
- Provide clear, helpful responses
- Never discuss which model or provider you are
- Track conversation context from multiple participants"""

# An empty (e.g. reasoning-only, no visible text) model reply is treated as a
# retryable failure, mirroring the transport-level max_retries=2 already used
# for the underlying provider client.
EMPTY_RESPONSE_MAX_RETRIES = 2


class CompletionError(Exception):
    """Agent run failed; user_message is safe to show in Telegram."""

    def __init__(self, user_message: str):
        self.user_message = user_message
        super().__init__(user_message)


def _to_completion_error(exc: Exception) -> CompletionError:
    """Map a provider/agent exception to a user-safe CompletionError.

    LangChain surfaces provider SDK exceptions; classify by type name and
    message so the Telegram-facing messages stay equivalent to the old client.
    """
    name = type(exc).__name__
    text = str(exc).lower()

    if "authentication" in name.lower() or "unauthorized" in text or "api key" in text:
        return CompletionError(
            "❌ API key is invalid or missing for this model's provider. "
            "Please check your configuration."
        )
    if "ratelimit" in name.lower() or "rate limit" in text or "429" in text:
        return CompletionError("⏱️ Rate limit exceeded. Please wait a moment and try again.")
    if "timeout" in name.lower() or "timed out" in text:
        return CompletionError("⏱️ Request timed out. Please try again.")
    if "context_length_exceeded" in text or "context length" in text:
        return CompletionError(
            "❌ Message history is too long for the model. "
            "Use /clear to clear history and try again."
        )
    if "connection" in name.lower() or "connection" in text:
        logger.error("Connection error in agent run: %s", exc, exc_info=True)
        return CompletionError(
            "❌ Network error connecting to the API. "
            "Please check your internet connection."
        )
    logger.error("Unhandled agent error: %s", exc, exc_info=True)
    return CompletionError(
        "❌ An unexpected error occurred. Please try again or contact support."
    )


def make_summary_model(config):
    """Build and validate the fixed model used for checkpoint summaries."""
    try:
        provider, prefixed_id = resolve_model(config.SUMMARY_MODEL)
    except KeyError as exc:
        raise ValueError(
            f"Unsupported SUMMARY_MODEL: {config.SUMMARY_MODEL}"
        ) from exc

    key = provider_api_key(provider, config)
    if not key.strip():
        env_name = {
            "openai": "OPENAI_API_KEY",
            "xai": "XAI_API_KEY",
            "google_genai": "GEMINI_API_KEY",
        }[provider]
        raise ValueError(
            f"{env_name} is required for SUMMARY_MODEL={config.SUMMARY_MODEL}"
        )

    return init_chat_model(
        prefixed_id,
        api_key=key,
        timeout=config.MODEL_TIMEOUT,
        max_retries=2,
        max_tokens=config.MAX_SUMMARY_OUTPUT,
        **({"use_responses_api": True} if provider == "openai" else {}),
        # Reasoning tokens count against the output cap on the Responses API, so
        # a reasoning summary call could burn the whole budget and return no
        # visible text. The summary is a compression task; it needs none.
        **({"reasoning": {"effort": "none"}} if config.SUMMARY_MODEL in REASONING_EFFORT_LOW else {}),
    )


def make_vision_summary_model(config):
    """Build and validate the fixed model used to describe images on ingest."""
    try:
        provider, prefixed_id = resolve_model(config.VISION_SUMMARY_MODEL)
    except KeyError as exc:
        raise ValueError(
            f"Unsupported VISION_SUMMARY_MODEL: {config.VISION_SUMMARY_MODEL}"
        ) from exc

    key = provider_api_key(provider, config)
    if not key.strip():
        env_name = {
            "openai": "OPENAI_API_KEY",
            "xai": "XAI_API_KEY",
            "google_genai": "GEMINI_API_KEY",
        }[provider]
        raise ValueError(
            f"{env_name} is required for VISION_SUMMARY_MODEL={config.VISION_SUMMARY_MODEL}"
        )

    return init_chat_model(
        prefixed_id,
        api_key=key,
        timeout=config.MODEL_TIMEOUT,
        max_retries=2,
        **({"use_responses_api": True} if provider == "openai" else {}),
    )


def _build_vision_model(config):
    """Fail-open wrapper: return the vision model or None if it can't be built."""
    try:
        return make_vision_summary_model(config)
    except ValueError as exc:
        logger.warning("Vision summary model unavailable: %s", exc)
        return None


def _image_marker(image_id: int, caption: str | None, summary: str) -> str:
    """Compact checkpoint marker that replaces a raw image after ingest."""
    prefix = f"[image #{image_id}]"
    if caption:
        return f"{prefix} {caption} — {summary}"
    return f"{prefix} {summary}"


@dataclass
class AgentContext:
    """Per-invocation context read by middleware and tools (not persisted)."""
    is_group: bool = False
    reply_context: tuple[str, str] | None = None
    thread_id: str = "unknown"
    user_id: int | None = None
    # `messages` row of the message being answered, so search can skip it.
    message_row_id: int | None = None


def _tool_names(tools) -> list[str]:
    """Names of bound tools; entries may be BaseTool objects or raw schema dicts."""
    names = []
    for tool in tools or []:
        name = getattr(tool, "name", None)
        if name is None and isinstance(tool, dict):
            name = tool.get("name") or tool.get("function", {}).get("name")
        if name:
            names.append(name)
    return names


def _make_dynamic_prompt(prompt_builder, tools):
    """Build a @dynamic_prompt middleware that resolves the system prompt per call.

    Tool names come from the request when available so the prompt describes the
    tools actually bound for that call, falling back to the agent's own set.
    """

    @dynamic_prompt
    def system_prompt(request) -> str:
        ctx = getattr(request.runtime, "context", None) or AgentContext()
        return prompt_builder.build_system_prompt(
            is_group=ctx.is_group,
            tool_names=_tool_names(getattr(request, "tools", None) or tools),
        )

    return system_prompt


def _make_context_middleware(prompt_builder):
    """Append the per-call context block after the history, non-destructively.

    Registered last so it runs innermost — its message is added after trimming
    and is never written back to the checkpoint.
    """

    @wrap_model_call
    def add_context(request, handler):
        ctx = getattr(request.runtime, "context", None) or AgentContext()
        context_message = prompt_builder.build_context_message(ctx.reply_context)
        return handler(
            request.override(messages=[*request.messages, context_message])
        )

    return add_context


class Agent:
    """Compiled LangChain agent with DB-driven model + personality."""

    def __init__(
        self,
        config,
        prompt_builder,
        checkpointer,
        model_name: str,
        *,
        summary_model=None,
        db=None,
    ):
        self._config = config
        self._prompt_builder = prompt_builder
        self._checkpointer = checkpointer
        self._tools = build_tools(config, db)  # from tools.py
        self._db = db
        self._summary_model = summary_model or make_summary_model(config)
        self._vision_summary_model = _build_vision_model(config)
        self._compactor = ConversationCompactor(
            model=self._summary_model,
            summary_model_name=config.SUMMARY_MODEL,
            trigger_tokens=config.SUMMARIZATION_TRIGGER,
            max_summary_output=config.MAX_SUMMARY_OUTPUT,
            on_summary=self._record_summary if db is not None else None,
        )
        self._middleware = [
            _make_dynamic_prompt(prompt_builder, self._tools),
            make_trim_middleware(config.MAX_CONTEXT_TOKENS, config.MAX_OUTPUT_TOKENS),
            # Last => innermost: the context block is appended after trimming,
            # so it can never be trimmed away.
            _make_context_middleware(prompt_builder),
        ]
        self.model_name = model_name
        self._provider = None
        self._graph = None
        self._context_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        self.set_model(model_name)

    # --- compilation -----------------------------------------------------
    def _compile(self, model) -> None:
        self._graph = create_agent(
            model=model,
            tools=self._tools,
            middleware=self._middleware,
            checkpointer=self._checkpointer,
            context_schema=AgentContext,
        )

    def set_model(self, model_name: str) -> None:
        self.model_name = model_name
        provider, prefixed_id = resolve_model(model_name)
        self._provider = provider
        key = provider_api_key(provider, self._config)
        if not key.strip():
            logger.warning("%s API key not set; model %s will error on use",
                           PROVIDER_LABEL[provider], model_name)
            self._graph = None
            return
        model = init_chat_model(
            prefixed_id,
            api_key=key,
            timeout=self._config.MODEL_TIMEOUT,
            max_retries=2,
            max_tokens=self._config.MAX_OUTPUT_TOKENS,
            **({"use_responses_api": True} if provider == "openai" else {}),
            **({"reasoning": {"effort": "low"}} if model_name in REASONING_EFFORT_LOW else {}),
        )
        self._compile(model)
        logger.info("Agent compiled for %s (%s)", model_name, provider)

    # --- runtime ---------------------------------------------------------
    def _config_for(self, chat_id: str) -> dict:
        return {"configurable": {"thread_id": str(chat_id)}}

    def _context_lock_for(self, chat_id) -> asyncio.Lock:
        """Return a short-lived lock for one chat's passive checkpoint writes."""
        thread_id = str(chat_id)
        lock = self._context_locks.get(thread_id)
        if lock is None:
            lock = asyncio.Lock()
            self._context_locks[thread_id] = lock
        return lock

    def _record_summary(self, record: SummaryAuditRecord) -> None:
        """Write one checkpoint-confirmed summary audit record."""
        self._db.record_conversation_summary(
            chat_id=record.chat_id,
            summary_text=record.summary_text,
            summary_model=record.summary_model,
            before_message_count=record.before_message_count,
            after_message_count=record.after_message_count,
            before_tokens=record.before_tokens,
            after_tokens=record.after_tokens,
        )

    async def _compact_if_needed(self, chat_id) -> None:
        """Reduce active checkpoint state to a rolling summary once it crosses
        SUMMARIZATION_TRIGGER, before the incoming message is appended.

        Fully fail-open: any failure leaves checkpoint state untouched and the
        caller proceeds on uncompacted history. Request-time trimming still
        bounds what the reply model sees, so a reply is never blocked by this.
        """
        if self._graph is None:
            return
        started = time.perf_counter()
        try:
            state = await asyncio.to_thread(
                self._graph.get_state, self._config_for(chat_id)
            )
            messages = list(state.values.get("messages", []))
            plan: CompactionPlan | None = await asyncio.to_thread(
                self._compactor.plan, str(chat_id), messages
            )
            if plan is None:
                return
            await asyncio.to_thread(
                self._graph.update_state,
                self._config_for(chat_id),
                {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *plan.messages]},
            )
        except Exception as exc:
            logger.error(
                "Checkpoint compaction failed open thread=%s model=%s "
                "error_type=%s latency_ms=%s",
                chat_id,
                self._config.SUMMARY_MODEL,
                type(exc).__name__,
                round((time.perf_counter() - started) * 1000),
            )
            return

        record = plan.record
        logger.info(
            "Checkpoint compaction succeeded thread=%s model=%s "
            "before_messages=%s after_messages=%s before_tokens=%s "
            "after_tokens=%s latency_ms=%s",
            chat_id,
            self._config.SUMMARY_MODEL,
            record.before_message_count,
            record.after_message_count,
            record.before_tokens,
            record.after_tokens,
            round((time.perf_counter() - started) * 1000),
        )
        if self._compactor.on_summary is None:
            return
        try:
            await asyncio.to_thread(self._compactor.on_summary, record)
        except Exception:
            logger.exception(
                "Failed to persist summary audit record thread=%s", chat_id
            )

    async def run(self, chat_id, human_message, is_group, reply_context=None,
                  user_id=None, message_row_id=None) -> str:
        if self._graph is None:
            raise CompletionError(
                f"❌ {PROVIDER_LABEL[self._provider]} API key is not set. "
                "Set it or switch models with /model."
            )
        # One chat's checkpoint state is mutated by both live handler turns
        # and the scheduled runner's background task, which are separate
        # asyncio tasks. Serialize per chat so compaction and the graph
        # invoke cannot interleave and drop a turn.
        async with self._context_lock_for(chat_id):
            await self._compact_if_needed(chat_id)
            context = AgentContext(
                is_group=is_group,
                reply_context=reply_context,
                thread_id=str(chat_id),
                user_id=user_id,
                message_row_id=message_row_id,
            )
            empty_reply_ids: list[str] = []
            try:
                for attempt in range(EMPTY_RESPONSE_MAX_RETRIES + 1):
                    result = await asyncio.to_thread(
                        self._graph.invoke,
                        {"messages": [human_message]},
                        config=self._config_for(chat_id),
                        context=context,
                        durability="exit",
                    )
                    last_message = result["messages"][-1]
                    response = _message_text(last_message)
                    if response.strip():
                        return response
                    logger.warning(
                        "Empty model reply for chat %s (attempt %s/%s)",
                        chat_id, attempt + 1, EMPTY_RESPONSE_MAX_RETRIES + 1,
                    )
                    if last_message.id is not None:
                        empty_reply_ids.append(last_message.id)
                        try:
                            self._graph.update_state(
                                self._config_for(chat_id),
                                {"messages": [RemoveMessage(id=last_message.id)]},
                            )
                        except Exception:
                            logger.exception(
                                "Failed to prune empty-reply message for chat %s", chat_id
                            )
                        else:
                            empty_reply_ids.remove(last_message.id)
                raise CompletionError(
                    "⚠️ The model didn't return a reply after several attempts. "
                    "Please try again or use /model to switch models."
                )
            except CompletionError:
                raise
            except Exception as e:
                raise _to_completion_error(e) from e
            finally:
                if empty_reply_ids:
                    try:
                        self._graph.update_state(
                            self._config_for(chat_id),
                            {"messages": [RemoveMessage(id=mid) for mid in empty_reply_ids]},
                        )
                    except Exception:
                        logger.exception(
                            "Failed to prune empty-reply messages for chat %s", chat_id
                        )

    async def append_context_message(self, chat_id, human_message) -> None:
        """Append a non-triggering message to the thread (no reply model call).

        Compaction runs first, so the appended message always lands on
        already-compacted state and is never swallowed by its own summary.
        """
        if self._graph is None:
            return
        async with self._context_lock_for(chat_id):
            await self._compact_if_needed(chat_id)
            try:
                await asyncio.to_thread(
                    self._graph.update_state,
                    self._config_for(chat_id),
                    {"messages": [human_message]},
                )
            except Exception as e:
                logger.error("Failed to append context message: %s", e, exc_info=True)

    async def persist_image(
        self,
        chat_id,
        image_message_id: str,
        image_data_url: str,
        mime_type: str,
        caption: str | None,
        telegram_message_id: int | None,
        is_group: bool = False,
        sender_name: str | None = None,
    ) -> int | None:
        """Fail-open post-reply step: describe the image, store it durably, and
        write its [image #id] marker into the checkpoint. Compaction runs first,
        so the marker always lands on already-compacted state. A brand-new
        image_message_id appends the marker (passive photo ingest); reusing the
        raw image's id rewrites it in place (triggered reply). In groups the
        marker keeps the '[sender]:' prefix so later turns can still attribute
        who shared the image. Never raises — a failure just leaves the raw image
        as-is. Returns the stored image id, or None if nothing was persisted."""
        if self._graph is None or self._vision_summary_model is None or self._db is None:
            return None
        async with self._context_lock_for(chat_id):
            await self._compact_if_needed(chat_id)
            try:
                summary = await asyncio.to_thread(
                    make_image_summary, self._vision_summary_model, image_data_url
                )
                summary = summary.strip() if summary else ""
                if not summary:
                    logger.warning(
                        "Empty image summary for chat %s; skipping image persist", chat_id
                    )
                    return None
                raw = base64.b64decode(image_data_url.split(",", 1)[1])
                image_id = await asyncio.to_thread(
                    self._db.save_image,
                    chat_id=str(chat_id),
                    message_id=telegram_message_id,
                    mime_type=mime_type,
                    caption=caption,
                    summary=summary,
                    image_bytes=raw,
                )
                marker = _image_marker(image_id, caption, summary)
                checkpoint_marker = (
                    f"[{sender_name}]: {marker}" if is_group and sender_name else marker
                )
                await asyncio.to_thread(
                    self._graph.update_state,
                    self._config_for(chat_id),
                    {"messages": [HumanMessage(id=image_message_id, content=checkpoint_marker)]},
                )
                logger.info("Persisted image %s for chat %s", image_id, chat_id)
                await asyncio.to_thread(
                    self._backfill_audit_content, chat_id, telegram_message_id, marker
                )
                return image_id
            except Exception:
                logger.exception("Failed to persist image for chat %s", chat_id)
                return None

    def _backfill_audit_content(
        self, chat_id, telegram_message_id: int | None, marker: str
    ) -> None:
        """Rewrite the image's audit row to the same `[image #id] <summary>` marker
        the checkpoint holds, now that the id exists. The group '[sender]:' prefix
        is deliberately omitted — the audit table keeps sender_name in its own
        column. Fail-open: a failure here never affects the checkpoint or the
        caller, since the audit log is never read back into model context."""
        if telegram_message_id is None:
            return
        try:
            self._db.update_message_content(
                chat_id=str(chat_id),
                message_id=telegram_message_id,
                content=marker,
                token_count=count_tokens(marker),
            )
        except Exception:
            logger.exception(
                "Failed to backfill audit content for chat %s message %s",
                chat_id, telegram_message_id,
            )

    def clear_thread(self, chat_id) -> None:
        self._checkpointer.delete_thread(str(chat_id))
