"""
agentic/agents/support_action_handler.py

LangGraph node: executes real support operations against the database.

Detects what action is needed from the ticket context and executes it:
  - Account lookup
  - Subscription check/update
  - Refund initiation
  - Ticket creation/update
"""

import json
from openai import OpenAI
from agentic.tools.account_tools import AccountTools
from agentic.tools.ticket_tools import TicketTools
from agentic.tools.subscription_tools import SubscriptionTools
from agentic.logger import log_tool_call

_client = OpenAI()
_account = AccountTools()
_ticket_tools = TicketTools()
_subscription = SubscriptionTools()

_ACTION_PROMPT = """You are a support action extractor for CultPass.

Given the customer message and ticket metadata, determine what database action(s) to take.

Return ONLY a JSON array of actions to perform (can be empty []):
[
  {"action": "lookup_account", "params": {"user_id": "..."}},
  {"action": "get_subscription", "params": {"user_id": "..."}},
  {"action": "initiate_refund", "params": {"user_id": "...", "ticket_id": "...", "amount": 14.99, "reason": "...", "refund_type": "full"}},
  {"action": "update_subscription", "params": {"user_id": "...", "new_plan": "premium"}},
  {"action": "get_refund_status", "params": {"user_id": "..."}}
]

Available actions:
- lookup_account: Always do this first if user_id is known
- get_subscription: When billing/plan/renewal questions
- initiate_refund: Only when customer explicitly requests refund and it's clearly warranted
- update_subscription: Only when customer explicitly requests plan change
- get_refund_status: When customer asks about existing refund

Return [] if no DB action is needed (KB answer is sufficient).
Return ONLY the JSON array, no markdown."""


def handle_support_action(state: dict) -> dict:
    messages = state.get("messages", [])
    user_id = state.get("user_id", "")
    ticket_id = state.get("ticket_id", "")
    category = state.get("category", "")
    kb_sufficient = state.get("kb_sufficient", False)

    last_human = ""
    for msg in reversed(messages):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "type", None)
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
        if role in ("human", "user"):
            last_human = content
            break

    context = f"""
Customer message: {last_human}
Category: {category}
User ID: {user_id}
Ticket ID: {ticket_id}
KB sufficient: {kb_sufficient}
"""

    action_results = {}

    try:
        resp = _client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": _ACTION_PROMPT},
                      {"role": "user", "content": context}],
            temperature=0, max_tokens=400,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        actions = json.loads(raw)
    except Exception:
        actions = []

    # Always look up account if we have a user_id
    if user_id and not any(a.get("action") == "lookup_account" for a in actions):
        actions.insert(0, {"action": "lookup_account", "params": {"user_id": user_id}})

    # Execute each action
    for action_item in actions:
        action = action_item.get("action", "")
        params = action_item.get("params", {})

        try:
            if action == "lookup_account":
                result = _account.lookup_account(**params)
                action_results["account"] = result
                log_tool_call(ticket_id, "lookup_account", params,
                              f"status={result.get('status')}", result.get("status") == "found")

            elif action == "get_subscription":
                p = {"user_id": params.get("user_id") or user_id}
                result = _subscription.get_subscription(**p)
                action_results["subscription"] = result
                log_tool_call(ticket_id, "get_subscription", p,
                              f"status={result.get('status')}", result.get("status") == "found")

            elif action == "initiate_refund":
                params.setdefault("ticket_id", ticket_id)
                params.setdefault("user_id", user_id)
                result = _subscription.initiate_refund(**params)
                action_results["refund"] = result
                log_tool_call(ticket_id, "initiate_refund", params,
                              f"refund_id={result.get('refund_id')}", result.get("status") == "initiated")

            elif action == "update_subscription":
                params.setdefault("user_id", user_id)
                result = _subscription.update_subscription(**params)
                action_results["subscription_update"] = result
                log_tool_call(ticket_id, "update_subscription", params,
                              f"status={result.get('status')}", result.get("status") == "updated")

            elif action == "get_refund_status":
                params.setdefault("user_id", user_id)
                result = _subscription.get_refund_status(**params)
                action_results["refund_status"] = result
                log_tool_call(ticket_id, "get_refund_status", params,
                              f"count={len(result.get('refunds', []))}", result.get("status") != "error")

        except Exception as e:
            action_results[action] = {"status": "error", "message": str(e)}
            log_tool_call(ticket_id, action, params, f"error: {e}", False)

    return {"action_results": json.dumps(action_results, ensure_ascii=False)}
