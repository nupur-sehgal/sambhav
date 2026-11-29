import json
import logging
import os
import re
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pymongo.errors import OperationFailure, ServerSelectionTimeoutError

from llm import get_llm, response_text
from query_generator import (
    MAX_ATTEMPTS,
    MAX_LIMIT,
    execute_pipeline,
    generate_mongodb_query,
)
from schema_retriever import retrieve_targets

logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 6
MAX_ROWS_FOR_ANSWER = 30
MAX_RESULT_CHARS = 6000
USE_LLM_ANSWER = os.getenv("LLM_DB_ANSWER", "false").strip().lower() == "true"


class ChatState(TypedDict, total=False):
    question: str
    history: list[dict]
    standalone: str
    candidates: list[tuple[str, str]]   # collections picked by schema retrieval
    db: str
    collection: str
    pipeline: list[dict] | None
    results: list[dict]
    answer: str
    attempts: int
    query_error: str | None
    error: str


REWRITE_SYSTEM = """Rewrite the user's latest message as a standalone question.

Use the conversation only to fill in what the message leaves out (for example
"and for 2023?" or "what about the first one?"). If the message already makes
sense on its own, return it unchanged. Reply with the question only."""

ANSWER_SYSTEM = """You answer questions using database query results.

Use only the results provided. Be concise and plain; do not mention MongoDB,
pipelines or JSON. If only some rows are shown out of a larger total, say so."""

FOLLOWUP_CUES = re.compile(
    r"\b(it|its|they|them|their|those|these|that|this|he|she|his|her|same|above|"
    r"previous|earlier|also|too|instead|again|else)\b"
    r"|^\s*(and|but|then|so|what about|how about)\b",
    re.IGNORECASE,
)


def _looks_like_followup(question: str) -> bool:
    return len(question.split()) < 5 or bool(FOLLOWUP_CUES.search(question))


def rewrite_node(state: ChatState) -> dict:
    question = state["question"].strip()
    history = (state.get("history") or [])[-MAX_HISTORY_MESSAGES:]

    if not history or not _looks_like_followup(question):
        return {"standalone": question}

    transcript = "\n".join(
        f"{m.get('role', 'user')}: {str(m.get('content', ''))[:500]}" for m in history
    )
    response = get_llm().invoke([
        SystemMessage(content=REWRITE_SYSTEM),
        HumanMessage(content=f"Conversation:\n{transcript}\n\nLatest message: {question}"),
    ])
    rewritten = response_text(response).strip().strip('"')
    if not rewritten or len(rewritten) > 500:
        rewritten = question
    return {"standalone": rewritten}


def retrieve_node(state: ChatState) -> dict:
    """Pick the most relevant collections once; retries reuse them."""
    return {"candidates": retrieve_targets(state["standalone"], k=3)}


def generate_query_node(state: ChatState) -> dict:
    attempts = state.get("attempts", 0) + 1
    try:
        query = generate_mongodb_query(
            state["standalone"],
            state["candidates"],
            previous_error=state.get("query_error"),
        )
    except ValueError as exc:
        return {"pipeline": None, "attempts": attempts, "query_error": str(exc)}

    return {
        "db": query["db"],
        "collection": query["collection"],
        "pipeline": query["pipeline"],
        "attempts": attempts,
        "query_error": None,
    }


def run_query_node(state: ChatState) -> dict:
    try:
        results = execute_pipeline(state["db"], state["collection"], state["pipeline"])
    except (OperationFailure, ValueError) as exc:
        return {"query_error": str(exc)}
    return {"results": results, "query_error": None}


def summarize_results(results: list[dict]) -> str:
    if not results:
        return "No records matched that question."
    if len(results) == 1:
        items = [(k, v) for k, v in results[0].items() if k != "_id"]
        if items and len(items) <= 4:
            return "Result: " + ", ".join(f"{k} = {v}" for k, v in items)
        return "Found 1 result. See the table below."
    note = f" (showing the first {MAX_LIMIT})" if len(results) >= MAX_LIMIT else ""
    return f"Found {len(results)} results{note}. See the table below."


def answer_db_node(state: ChatState) -> dict:
    results = state.get("results") or []
    if not results or not USE_LLM_ANSWER:
        return {"answer": summarize_results(results)}

    shown = json.dumps(results[:MAX_ROWS_FOR_ANSWER], default=str)[:MAX_RESULT_CHARS]
    response = get_llm().invoke([
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(content=(
            f"Question: {state['standalone']}\n\n"
            f"Query results ({len(results)} row(s) in total, "
            f"first {min(len(results), MAX_ROWS_FOR_ANSWER)} shown):\n{shown}"
        )),
    ])
    return {"answer": response_text(response).strip()
            or "The query returned results, but I could not summarise them."}


def fail_node(state: ChatState) -> dict:
    return {
        "answer": (
            "I couldn't turn that into a working database query. "
            "Try rephrasing it, or mention the specific fields you care about."
        ),
        "error": state.get("query_error") or "Query generation failed.",
        "results": [],
    }


def _retry_or_fail(state: ChatState) -> str:
    return "retry" if state.get("attempts", 0) < MAX_ATTEMPTS else "fail"


def after_generate(state: ChatState) -> str:
    return _retry_or_fail(state) if state.get("query_error") else "run"


def after_run(state: ChatState) -> str:
    return _retry_or_fail(state) if state.get("query_error") else "answer"


def build_graph():
    graph = StateGraph(ChatState)

    graph.add_node("rewrite", rewrite_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate_query", generate_query_node)
    graph.add_node("run_query", run_query_node)
    graph.add_node("answer_db", answer_db_node)
    graph.add_node("fail", fail_node)

    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "generate_query")
    graph.add_conditional_edges(
        "generate_query", after_generate,
        {"run": "run_query", "retry": "generate_query", "fail": "fail"},
    )
    graph.add_conditional_edges(
        "run_query", after_run,
        {"answer": "answer_db", "retry": "generate_query", "fail": "fail"},
    )
    graph.add_edge("answer_db", END)
    graph.add_edge("fail", END)

    return graph.compile()


chat_graph = build_graph()


def friendly_message(exc: Exception) -> str:
    text = f"{type(exc).__name__} {exc}"

    if isinstance(exc, ServerSelectionTimeoutError):
        return "I can't reach MongoDB. Check that the MongoDB service is running on localhost:27017."
    if "GOOGLE_API_KEY" in text:
        return "The Gemini API key is missing. Add GOOGLE_API_KEY to your .env file."
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        if "PerDay" in text:
            return ("Today's free-tier quota for this model is used up. Try a different "
                    "GEMINI_MODEL in .env, or wait until tomorrow.")
        wait = re.search(r"retry in ([\d.]+)s", text)
        when = f"about {round(float(wait.group(1)))} seconds" if wait else "a minute"
        return ("The free Gemini tier allows only a few requests per minute and that "
                f"limit was reached. Try again in {when}.")
    if "504" in text or "DEADLINE_EXCEEDED" in text or "timed out" in text.lower():
        return "The AI service took too long to respond. Try again, or try a different GEMINI_MODEL in .env."

    return "Something went wrong while processing your question. Check the terminal for details."


def ask(question: str, history: list[dict] | None = None) -> dict[str, Any]:
    try:
        return chat_graph.invoke({"question": question, "history": history or []})
    except Exception as exc:
        logger.exception("ask() failed")
        return {
            "question": question,
            "answer": friendly_message(exc),
            "error": f"{type(exc).__name__}: {exc}",
        }