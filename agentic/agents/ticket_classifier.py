"""
agentic/agents/ticket_classifier.py

LangGraph node: classifies incoming support tickets.

Outputs:
  category   : billing | access | technical | cancellation | account | membership | booking | other
  urgency    : low | medium | high | critical
  priority   : P1 | P2 | P3 | P4
  complexity : simple | complex
  intent     : resolve | escalate (initial routing hint)
  entities   : extracted keywords (e.g. article IDs, error messages, amounts)
"""

import json
from openai import OpenAI

_client = OpenAI()

_SYSTEM = """You are a support ticket classifier for CultPass, a cultural subscription service.

Classify the customer's message and return ONLY valid JSON with these fields:

{
  "category": "billing|access|technical|cancellation|account|membership|booking|other",
  "urgency": "low|medium|high|critical",
  "priority": "P1|P2|P3|P4",
  "complexity": "simple|complex",
  "intent": "resolve|escalate",
  "entities": ["list", "of", "key", "terms"],
  "subject": "One-line summary of the issue"
}

Classification rules:
- critical/P1: fraud, data breach, complete service outage, legal threat
- high/P2: account suspended, payment failed, denied museum access, refund > €50
- medium/P3: billing question, login issue, app bug, booking problem
- low/P4: general question, how-to, feature request

- complex: involves multiple systems, account history needed, or agent action required
- simple: answered by a FAQ/KB article

- intent=escalate if: urgency is critical or high AND complexity is complex
- intent=resolve otherwise (try KB first)

Return ONLY the JSON object, no markdown."""


def classify_ticket(state: dict) -> dict:
    messages = state.get("messages", [])
    last_human = ""
    for msg in reversed(messages):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "type", None)
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
        if role in ("human", "user"):
            last_human = content
            break

    if not last_human:
        return {"category": "other", "urgency": "low", "priority": "P4",
                "complexity": "simple", "intent": "resolve", "entities": [], "ticket_subject": "Unknown"}

    try:
        resp = _client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": _SYSTEM},
                      {"role": "user", "content": last_human}],
            temperature=0, max_tokens=200,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        result = json.loads(raw)
        return {
            "category":      result.get("category", "other"),
            "urgency":       result.get("urgency", "low"),
            "priority":      result.get("priority", "P4"),
            "complexity":    result.get("complexity", "simple"),
            "intent":        result.get("intent", "resolve"),
            "entities":      result.get("entities", []),
            "ticket_subject": result.get("subject", last_human[:80]),
        }
    except Exception as e:
        return {"category": "other", "urgency": "low", "priority": "P4",
                "complexity": "simple", "intent": "resolve",
                "entities": [], "ticket_subject": last_human[:80]}
