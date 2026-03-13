"""
agentic/agents/responder.py

LangGraph node: generates the final support response.

Synthesizes:
  1. Ticket classification (category, urgency, priority)
  2. KB articles retrieved
  3. Action results (account info, subscription, refund)
  4. Escalation info (if escalated)
  5. Conversation history
"""

import json
from openai import OpenAI
from langchain_core.messages import AIMessage
from agentic.tools.ticket_tools import TicketTools
from agentic.logger import log_ticket_resolved

_client = OpenAI()
_ticket_tools = TicketTools()

_SYSTEM = """You are a professional CultPass customer support agent. CultPass is a cultural subscription service.

Your job is to resolve support tickets clearly, empathetically, and accurately.

Guidelines:
- Be warm but professional. Acknowledge the customer's frustration when appropriate.
- If KB articles are provided, base your answer on them — do NOT invent policies.
- If action results are provided (account info, refunds, etc.), reference them specifically.
- If escalated, explain clearly: what happens next, who will help, and the expected timeline.
- Always close with a specific next step for the customer.
- Keep responses concise: 2-4 paragraphs max.
- Include ticket ID if one was created."""


def generate_response(state: dict) -> dict:
    messages = state.get("messages", [])
    ticket_id = state.get("ticket_id", "")
    category = state.get("category", "")
    urgency = state.get("urgency", "")
    priority = state.get("priority", "")
    kb_results = state.get("kb_results", [])
    action_results_raw = state.get("action_results", "{}")
    escalation_raw = state.get("escalation_info", "")

    try:
        action_results = json.loads(action_results_raw) if action_results_raw else {}
    except Exception:
        action_results = {}

    try:
        escalation_info = json.loads(escalation_raw) if escalation_raw else {}
    except Exception:
        escalation_info = {}

    # Build context block
    context_parts = []

    context_parts.append(f"Ticket: {ticket_id} | Category: {category} | Urgency: {urgency} | Priority: {priority}")

    if kb_results:
        kb_text = []
        for a in kb_results[:3]:
            kb_text.append(f"[{a['article_id']}] {a['title']} (confidence: {a['confidence']:.0%})\n{a['excerpt'][:300]}")
        context_parts.append("RELEVANT KB ARTICLES:\n" + "\n\n".join(kb_text))

    if action_results:
        context_parts.append("DATABASE RESULTS:\n" + json.dumps(action_results, indent=2)[:800])

    if escalation_info.get("escalated"):
        context_parts.append(
            f"ESCALATION: This ticket has been escalated to the {escalation_info['assigned_team']} team.\n"
            f"Reason: {escalation_info['reason']}\n"
            f"Priority: {escalation_info['priority']} | SLA: {escalation_info['sla']}"
        )

    context = "\n\n".join(context_parts)

    # Build OpenAI messages
    oai_msgs = [{"role": "system", "content": _SYSTEM}]
    if context:
        oai_msgs.append({"role": "system", "content": f"Support context:\n{context}"})

    for msg in messages:
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "type", None)
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
        if role in ("human", "user"):
            oai_msgs.append({"role": "user", "content": content})
        elif role in ("ai", "assistant"):
            oai_msgs.append({"role": "assistant", "content": content})

    try:
        resp = _client.chat.completions.create(
            model="gpt-4o-mini",
            messages=oai_msgs,
            temperature=0.5,
            max_tokens=600,
        )
        answer = resp.choices[0].message.content.strip()
    except Exception as e:
        answer = f"I apologize, but I encountered a technical issue. Please try again or contact support@cultpass.com. (Ref: {ticket_id})"

    # Determine resolution type and log
    if escalation_info.get("escalated"):
        resolution_type = "escalated"
        kb_used = ""
    else:
        resolution_type = "kb_resolved" if kb_results else "direct_response"
        kb_used = kb_results[0]["article_id"] if kb_results else ""

    # Update ticket status if resolved
    if ticket_id and ticket_id.startswith("TKT-") and not escalation_info.get("escalated"):
        try:
            _ticket_tools.update_ticket_status(
                ticket_id=ticket_id,
                new_status="resolved",
                resolution_note=f"Resolved via {resolution_type}. KB: {kb_used}",
            )
        except Exception:
            pass

    log_ticket_resolved(
        ticket_id=ticket_id,
        resolution_type=resolution_type,
        kb_article_used=kb_used,
        response_summary=answer[:200],
    )

    return {"messages": [AIMessage(content=answer)]}
