# CultPass Support Ticket Agent

A LangGraph-based **customer support ticket agent** for CultPass (a cultural subscription service). The agent classifies support tickets, searches a knowledge base, executes real database operations (account lookup, refunds, subscription updates), escalates complex cases, and logs all decisions.

---

## Architecture

```
START → ticket_classifier → support_action_handler
                                ├─► kb_retriever → responder         (resolved)
                                ├─► kb_retriever → escalation_handler → responder  (KB miss + high urgency)
                                └─► escalation_handler → responder    (critical/P1-P2 tickets)
```

### Agent Nodes

| Node | Role |
|------|------|
| `ticket_classifier` | Classifies: category, urgency (low→critical), priority (P1→P4), complexity, intent |
| `support_action_handler` | Looks up account, subscription; initiates refunds if warranted |
| `kb_retriever` | Semantic search over 16 support KB articles using ONNX embeddings |
| `escalation_handler` | Routes to correct team (billing-senior, operations, trust-safety…) with SLA |
| `responder` | Generates final response using KB articles + DB results + escalation context |

### Support Tools (DB-backed)

| Tool | Operations |
|------|-----------|
| `AccountTools` | `lookup_account`, `get_account_status` |
| `TicketTools` | `create_ticket`, `update_ticket_status`, `get_ticket`, `get_customer_tickets` |
| `SubscriptionTools` | `get_subscription`, `update_subscription`, `initiate_refund`, `get_refund_status` |
| `KBTools` | `search_kb` (semantic), `get_article` |

### Escalation Routing

| Category + Urgency | Team | Priority | SLA |
|---|---|---|---|
| billing + critical | billing-senior | P1 | 2hr 24/7 |
| billing + high | billing-team | P2 | 4 business hrs |
| access + critical | operations | P1 | 2hr 24/7 |
| access + high | operations | P2 | 4 business hrs |
| technical + critical | engineering | P1 | 2hr 24/7 |
| account + critical | trust-safety | P1 | 2hr 24/7 |
| cancellation + high | retention-team | P2 | 4 business hrs |

---

## Setup

### Prerequisites

| Requirement | Details |
|-------------|---------|
| Python | 3.11+ |
| OpenAI API key | For LLM chat only (GPT-4o-mini). **Not** needed for embeddings. |
| Jupyter | For setup notebooks |

> ✅ Embeddings use **ChromaDB built-in ONNX model** (~50MB, downloads once). No PyTorch. No API key for embeddings.

### Install

```bash
pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
# Edit .env — set OPENAI_API_KEY and OPENAI_BASE_URL
```

### Run Setup Notebooks (once)

```bash
# Step 1 — creates external.db (customers, subscriptions, tickets, refunds)
jupyter notebook 01_external_db_setup.ipynb

# Step 2 — creates core.db (KB articles) + ChromaDB vector index
jupyter notebook 02_core_db_setup.ipynb
```

### Run the Agent

```bash
python 03_agentic_app.py                          # default_user
python 03_agentic_app.py --user-id user_001       # Alice (premium, Paris)
python 03_agentic_app.py --user-id user_003       # Sofia (suspended account)
```

### Run Tests

```bash
pytest tests/ -v
```

---

## End-to-End Scenarios

### Scenario 1 — Successful Resolution (Billing Question)

```
You: I want a refund for my subscription

[LOG][ticket_received]   ticket_id=TKT-XXXXXX  user_id=user_001
[LOG][routing_decision]  category=billing  urgency=low  priority=P4  → kb_retriever
[LOG][kb_retrieval]      top=kb_005 "Refund Policy"  confidence=0.88  sufficient=True
[LOG][tool_call]         lookup_account  status=found
[LOG][routing_decision]  kb_sufficient=True  → responder
[LOG][ticket_resolved]   resolution_type=kb_resolved  kb_article=kb_005

Agent: Your refund eligibility depends on when you signed up...
  [Cites kb_005 — Refund Policy with specific steps]
```

### Scenario 2 — Escalation (Fraudulent Charge / Suspended Account)

```
You: My account is suspended and someone made a fraudulent charge — this is urgent

[LOG][ticket_received]   ticket_id=TKT-XXXXXX  user_id=user_003
[LOG][routing_decision]  category=account  urgency=critical  priority=P1  intent=escalate
[LOG][tool_call]         lookup_account  status=found  account_status=suspended
[LOG][routing_decision]  intent=escalate  → escalation_handler
[LOG][escalation]        assigned_team=trust-safety  priority=P1  sla=2 hours (24/7)
[LOG][ticket_resolved]   resolution_type=escalated

Agent: I understand this is urgent. Your ticket has been escalated to our Trust & Safety
team with P1 priority. Expected response: within 2 hours, 24/7. Ref: TKT-XXXXXX.
```

---

## Structured Logging

All events logged to `logs/support_agent.jsonl` (one JSON per line):

```json
{"event":"ticket_received","ticket_id":"TKT-ABC","user_id":"user_001","message_preview":"...","timestamp":"..."}
{"event":"routing_decision","ticket_id":"TKT-ABC","intent":"resolve","category":"billing","urgency":"low","priority":"P4","routed_to":"kb_retriever","reason":"..."}
{"event":"tool_call","ticket_id":"TKT-ABC","tool_name":"lookup_account","inputs":{},"result_summary":"status=found","success":true}
{"event":"kb_retrieval","ticket_id":"TKT-ABC","top_article_id":"kb_005","confidence_score":0.88,"sufficient_confidence":true}
{"event":"ticket_resolved","ticket_id":"TKT-ABC","resolution_type":"kb_resolved","kb_article_used":"kb_005"}
```

---

## File Structure

```
solution/
├── README.md
├── .env.example
├── requirements.txt
├── utils.py
├── 01_external_db_setup.ipynb       ← Creates external.db (customers, tickets, etc.)
├── 02_core_db_setup.ipynb           ← Creates core.db + ChromaDB KB index
├── 03_agentic_app.py                ← Main CLI entry point
├── agentic/
│   ├── logger.py                    ← Structured JSON logging
│   ├── workflow.py                  ← LangGraph StateGraph
│   ├── agents/
│   │   ├── ticket_classifier.py     ← Category, urgency, priority, complexity
│   │   ├── kb_retriever.py          ← Semantic search node
│   │   ├── support_action_handler.py← DB operations node
│   │   ├── escalation_handler.py    ← Team routing + SLA
│   │   └── responder.py             ← Response generation
│   ├── tools/
│   │   ├── account_tools.py         ← lookup_account, get_account_status
│   │   ├── ticket_tools.py          ← create/update/query tickets
│   │   ├── subscription_tools.py    ← subscription, refunds
│   │   └── kb_tools.py              ← search_kb, get_article
│   └── design/
│       └── README.md                ← Architecture docs
├── data/
│   ├── core/
│   │   ├── core.db                  ← KB articles (created by notebook 02)
│   │   └── support_articles.jsonl   ← 16 support KB articles
│   ├── external/
│   │   └── external.db              ← customers, tickets, etc. (created by notebook 01)
│   └── models/
│       └── chroma_db/               ← Vector index (created by notebook 02)
├── logs/
│   └── support_agent.jsonl          ← Structured event log (created at runtime)
└── tests/
    └── test_workflow.py             ← 30 tests (all mocked)
```

---

## Seeded Test Users

| user_id | Name | Plan | Status | City |
|---------|------|------|--------|------|
| user_001 | Alice Fontaine | premium | active | Paris |
| user_002 | Marco Bianchi | standard | active | Milan |
| user_003 | Sofia Andrade | family | **suspended** | Lisbon |
| user_004 | Kwame Owusu | premium | active | London |
| user_005 | Hana Müller | standard | active | Berlin |
| default_user | Demo User | standard | active | Amsterdam |

Try `--user-id user_003` to see escalation paths (suspended account).

## Knowledge Base Categories

| ID | Title | Category |
|----|-------|----------|
| kb_001 | Cancel Your CultPass Membership | cancellation |
| kb_002 | Billing Issues and Payment Failures | billing |
| kb_003 | Museum Access Denied | access |
| kb_004 | App Login and Account Access Issues | technical |
| kb_005 | Refund Policy | billing |
| kb_006 | Membership Plans & Upgrades | membership |
| kb_007 | Event Booking Problems | booking |
| kb_008 | App Crashes and Streaming | technical |
| kb_009 | Account Suspension | account |
| kb_010 | International Access | access |
| kb_011 | Transfer / Gift Membership | membership |
| kb_012 | Data Privacy and GDPR | account |
| kb_013 | Promo Codes and Referrals | billing |
| kb_014 | Accessibility Features | accessibility |
| kb_015 | Auto-Renewal Settings | billing |
| kb_016 | Escalation Policy | support |
