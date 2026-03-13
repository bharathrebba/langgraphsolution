# CultPass Support Ticket Agent — Architecture

## Overview

A LangGraph-based multi-agent customer support system for CultPass (cultural subscription platform). The agent classifies incoming tickets, retrieves relevant knowledge base articles, executes real database operations, escalates when needed, and generates structured support responses.

## Agent Workflow (LangGraph StateGraph)

```
START
  └─► ticket_classifier
        └─► support_action_handler   ← always runs (fetches account context)
              ├─► kb_retriever        ← if intent=resolve
              │     ├─► responder     ← if KB confidence ≥ 0.45
              │     └─► escalation_handler → responder   ← low confidence + high urgency
              └─► escalation_handler → responder          ← if intent=escalate (critical/P1-P2)
```

## Node Descriptions

| Node | File | Responsibility |
|------|------|---------------|
| `ticket_classifier` | `agents/ticket_classifier.py` | LLM-based classification: category, urgency, priority, complexity, intent |
| `support_action_handler` | `agents/support_action_handler.py` | Executes DB operations: account lookup, subscription, refund |
| `kb_retriever` | `agents/kb_retriever.py` | Semantic search over support KB (ChromaDB + ONNX) |
| `escalation_handler` | `agents/escalation_handler.py` | Assigns team, SLA, updates ticket to 'escalated' |
| `responder` | `agents/responder.py` | Generates final customer-facing response |

## State Schema

```python
class SupportState(TypedDict):
    messages:        list           # LangGraph message history (add_messages reducer)
    user_id:         str
    thread_id:       str
    ticket_id:       str            # Created at turn start (TKT-XXXXXXXX)
    # Classifier
    category:        str            # billing|access|technical|cancellation|account|membership
    urgency:         str            # low|medium|high|critical
    priority:        str            # P1|P2|P3|P4
    complexity:      str            # simple|complex
    intent:          str            # resolve|escalate
    entities:        list
    ticket_subject:  str
    # KB
    kb_results:      list           # Top articles with confidence scores
    kb_confidence:   float
    kb_sufficient:   bool           # True if top confidence ≥ 0.45
    # Actions
    action_results:  str            # JSON string of DB operation results
    # Escalation
    escalation_info: str            # JSON string with team, SLA, reason
```

## Routing Logic

```python
# After support_action_handler:
if intent == "escalate":          → escalation_handler
else:                             → kb_retriever

# After kb_retriever:
if kb_sufficient:                 → responder
elif urgency in ("high","critical") or escalate_if_unresolved:
                                  → escalation_handler
else:                             → responder
```

## Memory

- **Short-term**: `MemorySaver` checkpointer — full conversation context per `thread_id`
- **Structured logging**: Every routing decision, tool call, and outcome logged to `logs/support_agent.jsonl`

## Tools (MCP-style contract)

Each tool has: `name`, `description`, `input_schema`, `run(tool_name, tool_input)`.

| Tool | Class | Operations |
|------|-------|-----------|
| Account | `AccountTools` | `lookup_account`, `get_account_status` |
| Tickets | `TicketTools` | `create_ticket`, `update_ticket_status`, `get_ticket`, `get_customer_tickets` |
| Subscriptions | `SubscriptionTools` | `get_subscription`, `update_subscription`, `initiate_refund`, `get_refund_status` |
| KB | `KBTools` | `search_kb`, `get_article` |
