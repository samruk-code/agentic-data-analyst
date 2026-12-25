"""Assembles the agent: model, prompt, tools, and middleware."""

from collections.abc import Collection
from datetime import date

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelRetryMiddleware,
    ToolErrorMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy import Engine

from agent.audit import AuditLog
from agent.budget import TokenBudget, count_tokens
from agent.compression import TurnCompression
from agent.guards import AnswerGuard, AuditTrail, HumanReview, SessionLimits, ToolOutputGuard
from agent.memory import WorkingMemory, describe_sources
from agent.middleware import LoopGuard, is_transient, report_tool_crash
from agent.prompts import PROMPT_VERSION, render_system_prompt
from app.config import Settings
from tools.registry import ALL_SOURCES, build_tools
from tools.sandbox import Sandbox
from tools.schema_index import SchemaRetriever
from tools.store import ResultStore


def build_agent(
    model: BaseChatModel,
    *,
    small_model: BaseChatModel,
    checkpointer: BaseCheckpointSaver,
    store: ResultStore,
    engine: Engine,
    settings: Settings,
    retriever: SchemaRetriever,
    as_of: date,
    audit: AuditLog,
    sandbox: Sandbox | None = None,
    personal_engine: Engine | None = None,
    confirm_python: bool = False,
    retry_delay_s: float = 4.0,
    prompt_version: str = PROMPT_VERSION,
    sources: Collection[str] = ALL_SOURCES,
) -> CompiledStateGraph:
    """Build the ReAct agent. With confirm_python, it pauses before each python_executor call.

    Without a sandbox, Python is switched off. Without personal_engine, so is personal data.

    small_model reads each question and writes the summaries.
    """
    tools = build_tools(store, engine, settings, retriever, sandbox, sources)
    system_prompt = render_system_prompt(as_of, prompt_version)
    fixed_tokens = count_tokens([SystemMessage(system_prompt)], tools)
    budget = TokenBudget(settings.context_budget_tokens)
    middleware = [
        # Waits of about 4, 12, and 36 seconds outlast a per-minute rate limit.
        ModelRetryMiddleware(
            max_retries=3,
            retry_on=is_transient,
            on_failure="error",
            initial_delay=retry_delay_s,
            backoff_factor=3.0,
        ),
        # Hooks after the model run in reverse order: the answer is cleaned first, and the loop
        # guard comes last.
        LoopGuard(audit),
        SessionLimits(audit, settings),
        AnswerGuard(),
        WorkingMemory(small_model, audit, lambda: describe_sources(settings.upload_dir, sources)),
        TurnCompression(small_model, budget, fixed_tokens),
        # Around each tool call, from the outside in.
        AuditTrail(audit),
        ToolOutputGuard(audit),
        HumanReview(audit, store, personal_engine, confirm_python=confirm_python),
        ToolErrorMiddleware(report_tool_crash),
    ]
    return create_agent(
        model,
        tools,
        system_prompt=system_prompt,
        middleware=middleware,
        checkpointer=checkpointer,
    )
