"""
agentic/logger.py

Structured JSON logger for the CultPass Support Ticket Agent.

Logs every:
  - Ticket received (with metadata)
  - Routing decision (which agent node was chosen and why)
  - Tool call (name, inputs, result summary)
  - KB retrieval (query, top article, confidence score)
  - Escalation event (reason, urgency, priority)
  - Ticket resolution (outcome, response summary)

Logs are written to: logs/support_agent.jsonl (one JSON object per line)
Also emits to stdout for notebook visibility.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_LOG_DIR.mkdir(parents=True, exist_ok=True)
_LOG_FILE = _LOG_DIR / "support_agent.jsonl"


def _write(record: dict):
    """Append a log record to the JSONL file and print to stdout."""
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    line = json.dumps(record, ensure_ascii=False)
    with open(_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    # Stdout — color-coded by event type
    colors = {
        "ticket_received":   "\033[96m",   # cyan
        "routing_decision":  "\033[93m",   # yellow
        "tool_call":         "\033[92m",   # green
        "kb_retrieval":      "\033[94m",   # blue
        "escalation":        "\033[91m",   # red
        "ticket_resolved":   "\033[95m",   # magenta
        "error":             "\033[31m",   # dark red
    }
    reset = "\033[0m"
    color = colors.get(record.get("event"), "")
    print(f"{color}[LOG][{record['event']}] {json.dumps({k: v for k, v in record.items() if k not in ('timestamp', 'event')})}{reset}", flush=True)


# ── Public logging functions ──────────────────────────────────────────────────

def log_ticket_received(ticket_id: str, user_id: str, message: str, channel: str = "chat"):
    _write({
        "event": "ticket_received",
        "ticket_id": ticket_id,
        "user_id": user_id,
        "channel": channel,
        "message_preview": message[:120],
    })


def log_routing_decision(ticket_id: str, intent: str, category: str,
                         urgency: str, priority: str, complexity: str,
                         routed_to: str, reason: str):
    _write({
        "event": "routing_decision",
        "ticket_id": ticket_id,
        "intent": intent,
        "category": category,
        "urgency": urgency,
        "priority": priority,
        "complexity": complexity,
        "routed_to": routed_to,
        "reason": reason,
    })


def log_tool_call(ticket_id: str, tool_name: str, inputs: dict, result_summary: str, success: bool):
    _write({
        "event": "tool_call",
        "ticket_id": ticket_id,
        "tool_name": tool_name,
        "inputs": {k: str(v)[:80] for k, v in inputs.items()},
        "result_summary": result_summary[:200],
        "success": success,
    })


def log_kb_retrieval(ticket_id: str, query: str, top_article_id: str,
                     top_article_title: str, confidence: float, total_results: int):
    _write({
        "event": "kb_retrieval",
        "ticket_id": ticket_id,
        "query": query[:100],
        "top_article_id": top_article_id,
        "top_article_title": top_article_title,
        "confidence_score": round(confidence, 4),
        "total_results": total_results,
        "sufficient_confidence": confidence >= 0.45,
    })


def log_escalation(ticket_id: str, reason: str, urgency: str,
                   priority: str, assigned_team: str):
    _write({
        "event": "escalation",
        "ticket_id": ticket_id,
        "reason": reason,
        "urgency": urgency,
        "priority": priority,
        "assigned_team": assigned_team,
    })


def log_ticket_resolved(ticket_id: str, resolution_type: str,
                        kb_article_used: str, response_summary: str):
    _write({
        "event": "ticket_resolved",
        "ticket_id": ticket_id,
        "resolution_type": resolution_type,
        "kb_article_used": kb_article_used,
        "response_summary": response_summary[:200],
    })


def log_error(ticket_id: str, node: str, error: str):
    _write({
        "event": "error",
        "ticket_id": ticket_id,
        "node": node,
        "error": str(error)[:300],
    })
