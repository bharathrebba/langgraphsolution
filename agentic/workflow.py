"""
agentic/workflow.py

CultPass Support Ticket Agent — LangGraph StateGraph

Graph:
  START
    └─► ticket_classifier
          └─► support_action_handler   (always runs — fetches account/sub data)
                ├─► kb_retriever       (intent=resolve)
                │       ├─► responder  (kb_sufficient=True)
                │       └─► escalation_handler → responder  (kb_sufficient=False + high urgency)
                └─► escalation_handler → responder  (intent=escalate from classifier)

Short-term memory: MemorySaver (thread_id)
Structured logging: agentic/logger.py → logs/support_agent.jsonl
"""

from typing import Optional, Annotated
from typing_extensions import TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from agentic.agents.ticket_classifier import classify_ticket
from agentic.agents.kb_retriever import retrieve_kb
from agentic.agents.support_action_handler import handle_support_action
from agentic.agents.escalation_handler import handle_escalation
from agentic.agents.responder import generate_response
from agentic.tools.ticket_tools import TicketTools
from agentic.logger import log_ticket_received, log_routing_decision

_ticket_tools = TicketTools()


# ── State ─────────────────────────────────────────────────────────────────────

class SupportState(TypedDict):
    messages:        Annotated[list, add_messages]
    user_id:         str
    thread_id:       str
    ticket_id:       str
    # Classifier outputs
    category:        str
    urgency:         str
    priority:        str
    complexity:      str
    intent:          str
    entities:        list
    ticket_subject:  str
    # KB retrieval outputs
    kb_results:      list
    kb_confidence:   float
    kb_sufficient:   bool
    # Action outputs
    action_results:  str
    # Escalation output
    escalation_info: str


# ── Node wrappers ─────────────────────────────────────────────────────────────

def node_classifier(state: SupportState) -> dict:
    result = classify_ticket(state)
    ticket_id = state.get("ticket_id", "")
    log_routing_decision(
        ticket_id=ticket_id,
        intent=result.get("intent", "resolve"),
        category=result.get("category", "other"),
        urgency=result.get("urgency", "low"),
        priority=result.get("priority", "P4"),
        complexity=result.get("complexity", "simple"),
        routed_to="support_action_handler",
        reason="Always run action handler next to fetch account context",
    )
    return result


def node_action_handler(state: SupportState) -> dict:
    return handle_support_action(state)


def node_kb_retriever(state: SupportState) -> dict:
    return retrieve_kb(state)


def node_escalation(state: SupportState) -> dict:
    return handle_escalation(state)


def node_responder(state: SupportState) -> dict:
    return generate_response(state)


# ── Routing ───────────────────────────────────────────────────────────────────

def route_after_action(state: SupportState) -> str:
    """
    After the action handler, decide: try KB or escalate directly?

    Escalate directly if:
      - classifier said intent=escalate (critical/high + complex)
    Otherwise try KB retrieval first.
    """
    intent = state.get("intent", "resolve")
    urgency = state.get("urgency", "low")
    complexity = state.get("complexity", "simple")

    if intent == "escalate":
        log_routing_decision(
            ticket_id=state.get("ticket_id", ""),
            intent=intent, category=state.get("category", ""),
            urgency=urgency, priority=state.get("priority", ""),
            complexity=complexity,
            routed_to="escalation_handler",
            reason=f"Classifier flagged intent=escalate (urgency={urgency}, complexity={complexity})",
        )
        return "escalation_handler"

    log_routing_decision(
        ticket_id=state.get("ticket_id", ""),
        intent=intent, category=state.get("category", ""),
        urgency=urgency, priority=state.get("priority", ""),
        complexity=complexity,
        routed_to="kb_retriever",
        reason="Attempting KB resolution first",
    )
    return "kb_retriever"


def route_after_kb(state: SupportState) -> str:
    """
    After KB retrieval, decide: resolve from KB or escalate?

    Escalate if:
      - KB confidence insufficient AND urgency is high/critical
      - KB article's escalate_if_unresolved=True AND confidence is low
    Otherwise resolve directly.
    """
    ticket_id = state.get("ticket_id", "")
    kb_sufficient = state.get("kb_sufficient", False)
    urgency = state.get("urgency", "low")
    kb_results = state.get("kb_results", [])

    top_article_escalate = (
        kb_results[0].get("escalate_if_unresolved", False) if kb_results else False
    )

    should_escalate = (
        (not kb_sufficient and urgency in ("high", "critical"))
        or (not kb_sufficient and top_article_escalate)
    )

    if should_escalate:
        log_routing_decision(
            ticket_id=ticket_id, intent="escalate",
            category=state.get("category", ""), urgency=urgency,
            priority=state.get("priority", ""), complexity=state.get("complexity", ""),
            routed_to="escalation_handler",
            reason=f"KB confidence={state.get('kb_confidence', 0):.2f} insufficient for urgency={urgency}",
        )
        return "escalation_handler"

    log_routing_decision(
        ticket_id=ticket_id, intent="resolve",
        category=state.get("category", ""), urgency=urgency,
        priority=state.get("priority", ""), complexity=state.get("complexity", ""),
        routed_to="responder",
        reason=f"KB sufficient (confidence={state.get('kb_confidence', 0):.2f})",
    )
    return "responder"


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph():
    builder = StateGraph(SupportState)

    builder.add_node("ticket_classifier",     node_classifier)
    builder.add_node("support_action_handler", node_action_handler)
    builder.add_node("kb_retriever",          node_kb_retriever)
    builder.add_node("escalation_handler",    node_escalation)
    builder.add_node("responder",             node_responder)

    builder.add_edge(START, "ticket_classifier")
    builder.add_edge("ticket_classifier", "support_action_handler")

    builder.add_conditional_edges(
        "support_action_handler",
        route_after_action,
        {"kb_retriever": "kb_retriever", "escalation_handler": "escalation_handler"},
    )

    builder.add_conditional_edges(
        "kb_retriever",
        route_after_kb,
        {"responder": "responder", "escalation_handler": "escalation_handler"},
    )

    builder.add_edge("escalation_handler", "responder")
    builder.add_edge("responder", END)

    return builder.compile(checkpointer=MemorySaver())


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


# ── Public API ────────────────────────────────────────────────────────────────

def chat(user_message: str, user_id: str = "guest", thread_id: str = "default") -> str:
    from langchain_core.messages import HumanMessage

    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}

    # Create a ticket ID for this turn
    ticket_id = f"TKT-{uuid4().hex[:8].upper()}"
    log_ticket_received(ticket_id=ticket_id, user_id=user_id,
                        message=user_message, channel="chat")

    # Create ticket record in DB
    try:
        _ticket_tools.create_ticket(
            user_id=user_id,
            category="unknown",
            urgency="medium",
            priority="P3",
            subject=user_message[:80],
            description=user_message,
        )
    except Exception:
        pass

    state = {
        "messages": [HumanMessage(content=user_message)],
        "user_id": user_id,
        "thread_id": thread_id,
        "ticket_id": ticket_id,
        "category": "", "urgency": "", "priority": "",
        "complexity": "", "intent": "", "entities": [],
        "ticket_subject": "",
        "kb_results": [], "kb_confidence": 0.0, "kb_sufficient": False,
        "action_results": "", "escalation_info": "",
    }

    result = graph.invoke(state, config=config)

    for msg in reversed(result.get("messages", [])):
        if getattr(msg, "type", None) == "ai":
            return msg.content
    return "I'm sorry, I couldn't process your request. Please contact support@cultpass.com."
