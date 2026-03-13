"""
agentic/agents/kb_retriever.py

LangGraph node: searches the support knowledge base and populates
state["kb_results"] with top articles and a confidence score.
"""

from agentic.tools.kb_tools import KBTools
from agentic.logger import log_kb_retrieval

_kb = KBTools()


def retrieve_kb(state: dict) -> dict:
    messages = state.get("messages", [])
    entities = state.get("entities", [])
    category = state.get("category", "")
    ticket_id = state.get("ticket_id", "unknown")

    # Build search query from latest user message + entities
    last_human = ""
    for msg in reversed(messages):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "type", None)
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
        if role in ("human", "user"):
            last_human = content
            break

    query = last_human.strip()
    if entities:
        query = query + " " + " ".join(entities[:4])

    try:
        result = _kb.search_kb(
            query=query,
            n_results=4,
            category_filter=category if category != "other" else None,
        )
    except Exception as e:
        result = {"articles": [], "top_confidence": 0.0, "sufficient": False}

    # Log KB retrieval
    articles = result.get("articles", [])
    top = articles[0] if articles else {}
    log_kb_retrieval(
        ticket_id=ticket_id,
        query=query[:100],
        top_article_id=top.get("article_id", "none"),
        top_article_title=top.get("title", "none"),
        confidence=result.get("top_confidence", 0.0),
        total_results=len(articles),
    )

    return {
        "kb_results": result.get("articles", []),
        "kb_confidence": result.get("top_confidence", 0.0),
        "kb_sufficient": result.get("sufficient", False),
    }
