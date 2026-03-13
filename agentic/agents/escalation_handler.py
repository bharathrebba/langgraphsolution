"""
agentic/agents/escalation_handler.py

LangGraph node: handles ticket escalation.

Triggered when:
  - urgency is critical or high AND complexity is complex
  - KB confidence is below threshold after retrieval
  - Category requires agent (account suspension, billing dispute > €100)

Updates the ticket status to 'escalated' and sets assigned_team.
"""

import json
from agentic.tools.ticket_tools import TicketTools
from agentic.logger import log_escalation

_ticket_tools = TicketTools()

# Routing rules: which team handles which category + urgency
_TEAM_ROUTING = {
    ("billing", "critical"):  ("billing-senior", "P1"),
    ("billing", "high"):      ("billing-team", "P2"),
    ("billing", "medium"):    ("billing-team", "P3"),
    ("access", "critical"):   ("operations", "P1"),
    ("access", "high"):       ("operations", "P2"),
    ("technical", "critical"):("engineering", "P1"),
    ("technical", "high"):    ("engineering", "P2"),
    ("account", "critical"):  ("trust-safety", "P1"),
    ("account", "high"):      ("trust-safety", "P2"),
    ("cancellation", "high"): ("retention-team", "P2"),
}

_SLA = {"P1": "2 hours (24/7)", "P2": "4 business hours",
        "P3": "1 business day", "P4": "3 business days"}


def handle_escalation(state: dict) -> dict:
    ticket_id = state.get("ticket_id", "unknown")
    category = state.get("category", "other")
    urgency = state.get("urgency", "medium")
    priority = state.get("priority", "P3")
    kb_confidence = state.get("kb_confidence", 0.0)
    kb_sufficient = state.get("kb_sufficient", False)

    # Determine escalation reason
    if urgency == "critical":
        reason = "Critical urgency — immediate human review required"
    elif not kb_sufficient and urgency in ("high", "critical"):
        reason = f"No sufficient KB match (confidence={kb_confidence:.2f}) for high-urgency ticket"
    elif not kb_sufficient:
        reason = f"KB confidence too low ({kb_confidence:.2f}) — requires human review"
    else:
        reason = f"Complex {category} issue — agent action required"

    # Pick team
    team_key = (category, urgency)
    assigned_team, escalated_priority = _TEAM_ROUTING.get(
        team_key, ("general-support", priority)
    )

    sla = _SLA.get(escalated_priority, _SLA["P3"])

    # Log escalation
    log_escalation(
        ticket_id=ticket_id,
        reason=reason,
        urgency=urgency,
        priority=escalated_priority,
        assigned_team=assigned_team,
    )

    # Update ticket in DB if we have a real ticket_id
    if ticket_id and ticket_id != "unknown" and ticket_id.startswith("TKT-"):
        try:
            _ticket_tools.update_ticket_status(
                ticket_id=ticket_id,
                new_status="escalated",
                resolution_note=f"Escalated to {assigned_team}: {reason}",
            )
        except Exception:
            pass

    escalation_info = {
        "escalated": True,
        "reason": reason,
        "assigned_team": assigned_team,
        "priority": escalated_priority,
        "sla": sla,
        "ticket_id": ticket_id,
    }

    return {"escalation_info": json.dumps(escalation_info)}
