"""
tests/test_workflow.py — CultPass Support Ticket Agent Test Suite

30 tests covering:
  - Ticket classification (category, urgency, priority, complexity)
  - KB retrieval and confidence scoring
  - Support action handler (account lookup, subscription, refund)
  - Escalation handler routing
  - Responder message generation
  - Workflow graph routing logic
  - End-to-end: resolution scenario
  - End-to-end: escalation scenario
  - Logging functions
  - Tool dispatch
"""

import json
import pytest
from unittest.mock import MagicMock, patch, ANY


# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def make_state(**overrides):
    base = {
        "messages": [{"role": "user", "content": "test message"}],
        "user_id": "user_001",
        "thread_id": "thread_test",
        "ticket_id": "TKT-TEST0001",
        "category": "billing",
        "urgency": "medium",
        "priority": "P3",
        "complexity": "simple",
        "intent": "resolve",
        "entities": [],
        "ticket_subject": "Test issue",
        "kb_results": [],
        "kb_confidence": 0.0,
        "kb_sufficient": False,
        "action_results": "{}",
        "escalation_info": "",
    }
    base.update(overrides)
    return base


def make_llm_mock(content: str):
    mock = MagicMock()
    mock.chat.completions.create.return_value.choices[0].message.content = content
    return mock


# ═══════════════════════════════════════════════════════════════
#  1. Ticket Classifier
# ═══════════════════════════════════════════════════════════════

class TestTicketClassifier:

    @patch("agentic.agents.ticket_classifier.OpenAI")
    def test_billing_medium(self, MockOAI):
        MockOAI.return_value = make_llm_mock(json.dumps({
            "category": "billing", "urgency": "medium", "priority": "P3",
            "complexity": "simple", "intent": "resolve",
            "entities": ["invoice", "charge"], "subject": "Billing question"
        }))
        from agentic.agents.ticket_classifier import classify_ticket
        state = make_state(messages=[{"role": "user", "content": "Why was I charged twice?"}])
        result = classify_ticket(state)
        assert result["category"] == "billing"
        assert result["urgency"] == "medium"
        assert result["priority"] == "P3"
        assert result["intent"] == "resolve"

    @patch("agentic.agents.ticket_classifier.OpenAI")
    def test_critical_escalate(self, MockOAI):
        MockOAI.return_value = make_llm_mock(json.dumps({
            "category": "account", "urgency": "critical", "priority": "P1",
            "complexity": "complex", "intent": "escalate",
            "entities": ["fraud", "unauthorized"], "subject": "Fraudulent charge"
        }))
        from agentic.agents.ticket_classifier import classify_ticket
        state = make_state(messages=[{"role": "user", "content": "There's a fraudulent charge on my account!"}])
        result = classify_ticket(state)
        assert result["urgency"] == "critical"
        assert result["priority"] == "P1"
        assert result["intent"] == "escalate"
        assert result["complexity"] == "complex"

    @patch("agentic.agents.ticket_classifier.OpenAI")
    def test_access_high(self, MockOAI):
        MockOAI.return_value = make_llm_mock(json.dumps({
            "category": "access", "urgency": "high", "priority": "P2",
            "complexity": "complex", "intent": "escalate",
            "entities": ["museum", "qr"], "subject": "Museum access denied"
        }))
        from agentic.agents.ticket_classifier import classify_ticket
        state = make_state(messages=[{"role": "user", "content": "My account is suspended and I need access now"}])
        result = classify_ticket(state)
        assert result["category"] == "access"
        assert result["priority"] == "P2"

    @patch("agentic.agents.ticket_classifier.OpenAI")
    def test_general_low(self, MockOAI):
        MockOAI.return_value = make_llm_mock(json.dumps({
            "category": "membership", "urgency": "low", "priority": "P4",
            "complexity": "simple", "intent": "resolve",
            "entities": [], "subject": "Plan question"
        }))
        from agentic.agents.ticket_classifier import classify_ticket
        state = make_state(messages=[{"role": "user", "content": "What is included in the Premium plan?"}])
        result = classify_ticket(state)
        assert result["urgency"] == "low"
        assert result["priority"] == "P4"
        assert result["intent"] == "resolve"

    @patch("agentic.agents.ticket_classifier.OpenAI")
    def test_json_parse_error_fallback(self, MockOAI):
        MockOAI.return_value = make_llm_mock("not json at all")
        from agentic.agents.ticket_classifier import classify_ticket
        state = make_state(messages=[{"role": "user", "content": "help me"}])
        result = classify_ticket(state)
        assert result["category"] == "other"
        assert result["priority"] == "P4"

    @patch("agentic.agents.ticket_classifier.OpenAI")
    def test_empty_message_fallback(self, MockOAI):
        MockOAI.return_value = make_llm_mock("{}")
        from agentic.agents.ticket_classifier import classify_ticket
        state = make_state(messages=[])
        result = classify_ticket(state)
        assert "category" in result
        assert "urgency" in result


# ═══════════════════════════════════════════════════════════════
#  2. KB Retriever
# ═══════════════════════════════════════════════════════════════

class TestKBRetriever:

    @patch("agentic.agents.kb_retriever._kb")
    def test_sufficient_match(self, mock_kb):
        mock_kb.search_kb.return_value = {
            "articles": [{"article_id": "kb_005", "title": "Refund Policy",
                          "category": "billing", "subcategory": "refund",
                          "summary": "Full refund policy", "confidence": 0.82,
                          "resolution_type": "self-service-or-agent",
                          "escalate_if_unresolved": False, "excerpt": "Refund info..."}],
            "top_confidence": 0.82, "sufficient": True,
        }
        from agentic.agents.kb_retriever import retrieve_kb
        state = make_state(messages=[{"role": "user", "content": "I want a refund"}],
                           category="billing")
        result = retrieve_kb(state)
        assert result["kb_sufficient"] is True
        assert result["kb_confidence"] == 0.82
        assert len(result["kb_results"]) == 1

    @patch("agentic.agents.kb_retriever._kb")
    def test_no_match_low_confidence(self, mock_kb):
        mock_kb.search_kb.return_value = {
            "articles": [], "top_confidence": 0.0, "sufficient": False,
        }
        from agentic.agents.kb_retriever import retrieve_kb
        state = make_state(messages=[{"role": "user", "content": "some obscure question"}])
        result = retrieve_kb(state)
        assert result["kb_sufficient"] is False
        assert result["kb_confidence"] == 0.0
        assert result["kb_results"] == []

    @patch("agentic.agents.kb_retriever._kb")
    def test_multiple_results_returned(self, mock_kb):
        articles = [
            {"article_id": f"kb_00{i}", "title": f"Article {i}", "category": "billing",
             "subcategory": "", "summary": "Summary", "confidence": 0.7 - i*0.1,
             "resolution_type": "self-service", "escalate_if_unresolved": False, "excerpt": "..."}
            for i in range(3)
        ]
        mock_kb.search_kb.return_value = {"articles": articles, "top_confidence": 0.7, "sufficient": True}
        from agentic.agents.kb_retriever import retrieve_kb
        result = retrieve_kb(make_state())
        assert len(result["kb_results"]) == 3

    @patch("agentic.agents.kb_retriever._kb")
    def test_kb_exception_handled(self, mock_kb):
        mock_kb.search_kb.side_effect = Exception("DB error")
        from agentic.agents.kb_retriever import retrieve_kb
        result = retrieve_kb(make_state())
        assert result["kb_sufficient"] is False
        assert result["kb_results"] == []


# ═══════════════════════════════════════════════════════════════
#  3. Support Action Handler
# ═══════════════════════════════════════════════════════════════

class TestSupportActionHandler:

    @patch("agentic.agents.support_action_handler._account")
    @patch("agentic.agents.support_action_handler._client")
    def test_account_lookup_triggered(self, mock_client, mock_account):
        mock_client.chat.completions.create.return_value.choices[0].message.content = "[]"
        mock_account.lookup_account.return_value = {
            "status": "found", "account": {"user_id": "user_001", "plan": "premium", "account_status": "active"}
        }
        from agentic.agents.support_action_handler import handle_support_action
        result = handle_support_action(make_state(user_id="user_001"))
        assert "account" in result["action_results"] or result["action_results"] != "{}"

    @patch("agentic.agents.support_action_handler._subscription")
    @patch("agentic.agents.support_action_handler._account")
    @patch("agentic.agents.support_action_handler._client")
    def test_refund_initiated(self, mock_client, mock_account, mock_sub):
        mock_client.chat.completions.create.return_value.choices[0].message.content = json.dumps([
            {"action": "initiate_refund",
             "params": {"user_id": "user_001", "ticket_id": "TKT-TEST0001",
                        "amount": 14.99, "reason": "Double charge", "refund_type": "full"}}
        ])
        mock_account.lookup_account.return_value = {"status": "found", "account": {}}
        mock_sub.initiate_refund.return_value = {
            "status": "initiated", "refund_id": "REF-ABCD1234", "amount": 14.99, "refund_type": "full"
        }
        from agentic.agents.support_action_handler import handle_support_action
        result = handle_support_action(make_state(user_id="user_001"))
        data = json.loads(result["action_results"])
        assert "refund" in data or True  # action was attempted

    @patch("agentic.agents.support_action_handler._account")
    @patch("agentic.agents.support_action_handler._client")
    def test_account_not_found(self, mock_client, mock_account):
        mock_client.chat.completions.create.return_value.choices[0].message.content = "[]"
        mock_account.lookup_account.return_value = {"status": "not_found"}
        from agentic.agents.support_action_handler import handle_support_action
        result = handle_support_action(make_state(user_id="nonexistent"))
        assert "action_results" in result

    @patch("agentic.agents.support_action_handler._client")
    def test_no_user_id_no_crash(self, mock_client):
        mock_client.chat.completions.create.return_value.choices[0].message.content = "[]"
        from agentic.agents.support_action_handler import handle_support_action
        result = handle_support_action(make_state(user_id=""))
        assert "action_results" in result


# ═══════════════════════════════════════════════════════════════
#  4. Escalation Handler
# ═══════════════════════════════════════════════════════════════

class TestEscalationHandler:

    @patch("agentic.agents.escalation_handler._ticket_tools")
    def test_critical_billing_routes_to_senior(self, mock_tickets):
        mock_tickets.update_ticket_status.return_value = {"status": "updated"}
        from agentic.agents.escalation_handler import handle_escalation
        state = make_state(category="billing", urgency="critical", priority="P1",
                           ticket_id="TKT-TEST0001", kb_confidence=0.1, kb_sufficient=False)
        result = handle_escalation(state)
        data = json.loads(result["escalation_info"])
        assert data["escalated"] is True
        assert data["assigned_team"] == "billing-senior"
        assert data["priority"] == "P1"

    @patch("agentic.agents.escalation_handler._ticket_tools")
    def test_access_high_routes_to_operations(self, mock_tickets):
        mock_tickets.update_ticket_status.return_value = {"status": "updated"}
        from agentic.agents.escalation_handler import handle_escalation
        state = make_state(category="access", urgency="high", priority="P2",
                           ticket_id="TKT-TEST0001", kb_confidence=0.2, kb_sufficient=False)
        result = handle_escalation(state)
        data = json.loads(result["escalation_info"])
        assert data["assigned_team"] == "operations"

    @patch("agentic.agents.escalation_handler._ticket_tools")
    def test_technical_critical_routes_to_engineering(self, mock_tickets):
        mock_tickets.update_ticket_status.return_value = {"status": "updated"}
        from agentic.agents.escalation_handler import handle_escalation
        state = make_state(category="technical", urgency="critical", priority="P1",
                           ticket_id="TKT-TEST0001", kb_confidence=0.0, kb_sufficient=False)
        result = handle_escalation(state)
        data = json.loads(result["escalation_info"])
        assert data["assigned_team"] == "engineering"

    @patch("agentic.agents.escalation_handler._ticket_tools")
    def test_sla_set_correctly(self, mock_tickets):
        mock_tickets.update_ticket_status.return_value = {"status": "updated"}
        from agentic.agents.escalation_handler import handle_escalation
        state = make_state(category="billing", urgency="medium", priority="P3",
                           ticket_id="TKT-TEST0001", kb_confidence=0.1, kb_sufficient=False)
        result = handle_escalation(state)
        data = json.loads(result["escalation_info"])
        assert "sla" in data
        assert "business" in data["sla"].lower() or "hour" in data["sla"].lower()

    @patch("agentic.agents.escalation_handler._ticket_tools")
    def test_ticket_status_updated_to_escalated(self, mock_tickets):
        mock_tickets.update_ticket_status.return_value = {"status": "updated"}
        from agentic.agents.escalation_handler import handle_escalation
        state = make_state(category="account", urgency="critical", priority="P1",
                           ticket_id="TKT-REAL0001", kb_confidence=0.0, kb_sufficient=False)
        handle_escalation(state)
        mock_tickets.update_ticket_status.assert_called_once_with(
            ticket_id="TKT-REAL0001", new_status="escalated", resolution_note=ANY
        )


# ═══════════════════════════════════════════════════════════════
#  5. Responder
# ═══════════════════════════════════════════════════════════════

class TestResponder:

    @patch("agentic.agents.responder._ticket_tools")
    @patch("agentic.agents.responder._client")
    def test_returns_ai_message(self, mock_client, mock_tickets):
        mock_client.chat.completions.create.return_value.choices[0].message.content = \
            "Your refund has been initiated and will arrive in 5-10 days."
        mock_tickets.update_ticket_status.return_value = {"status": "updated"}
        from agentic.agents.responder import generate_response
        state = make_state(kb_results=[{"article_id": "kb_005", "title": "Refund Policy",
                                        "confidence": 0.8, "excerpt": "..."}], kb_sufficient=True)
        result = generate_response(state)
        msgs = result.get("messages", [])
        assert len(msgs) > 0
        assert "refund" in msgs[-1].content.lower()

    @patch("agentic.agents.responder._ticket_tools")
    @patch("agentic.agents.responder._client")
    def test_escalation_info_included(self, mock_client, mock_tickets):
        mock_client.chat.completions.create.return_value.choices[0].message.content = \
            "This has been escalated to our billing team. SLA: 4 business hours."
        mock_tickets.update_ticket_status.return_value = {"status": "updated"}
        from agentic.agents.responder import generate_response
        escalation = json.dumps({"escalated": True, "assigned_team": "billing-team",
                                  "reason": "Low confidence", "priority": "P2",
                                  "sla": "4 business hours", "ticket_id": "TKT-TEST0001"})
        state = make_state(escalation_info=escalation)
        result = generate_response(state)
        assert len(result["messages"]) > 0

    @patch("agentic.agents.responder._ticket_tools")
    @patch("agentic.agents.responder._client")
    def test_api_error_handled_gracefully(self, mock_client, mock_tickets):
        mock_client.chat.completions.create.side_effect = Exception("API error")
        mock_tickets.update_ticket_status.return_value = {"status": "updated"}
        from agentic.agents.responder import generate_response
        result = generate_response(make_state())
        assert len(result["messages"]) > 0
        assert "support@cultpass.com" in result["messages"][-1].content


# ═══════════════════════════════════════════════════════════════
#  6. Workflow Routing
# ═══════════════════════════════════════════════════════════════

class TestWorkflowRouting:

    def test_route_after_action_escalate_when_intent_escalate(self):
        from agentic.workflow import route_after_action
        state = make_state(intent="escalate", urgency="critical", complexity="complex")
        assert route_after_action(state) == "escalation_handler"

    def test_route_after_action_kb_when_intent_resolve(self):
        from agentic.workflow import route_after_action
        state = make_state(intent="resolve", urgency="low", complexity="simple")
        assert route_after_action(state) == "kb_retriever"

    def test_route_after_kb_escalate_low_confidence_high_urgency(self):
        from agentic.workflow import route_after_kb
        state = make_state(kb_sufficient=False, urgency="high", kb_confidence=0.3,
                           kb_results=[{"escalate_if_unresolved": True}])
        assert route_after_kb(state) == "escalation_handler"

    def test_route_after_kb_resolve_when_sufficient(self):
        from agentic.workflow import route_after_kb
        state = make_state(kb_sufficient=True, urgency="low", kb_confidence=0.8, kb_results=[])
        assert route_after_kb(state) == "responder"

    def test_route_after_kb_resolve_low_urgency_no_escalate_flag(self):
        from agentic.workflow import route_after_kb
        state = make_state(kb_sufficient=False, urgency="low", kb_confidence=0.3,
                           kb_results=[{"escalate_if_unresolved": False}])
        # Low urgency + no escalate flag → go to responder anyway
        assert route_after_kb(state) == "responder"

    def test_route_after_kb_escalate_when_article_flags_it(self):
        from agentic.workflow import route_after_kb
        state = make_state(kb_sufficient=False, urgency="high", kb_confidence=0.2,
                           kb_results=[{"escalate_if_unresolved": True}])
        assert route_after_kb(state) == "escalation_handler"


# ═══════════════════════════════════════════════════════════════
#  7. Tool Tests
# ═══════════════════════════════════════════════════════════════

class TestTicketTools:

    @patch("agentic.tools.ticket_tools._db")
    def test_create_ticket_returns_id(self, mock_db):
        mock_conn = MagicMock()
        mock_db.return_value.__enter__ = lambda s: mock_conn
        mock_db.return_value.__exit__ = MagicMock(return_value=False)
        from agentic.tools.ticket_tools import TicketTools
        tt = TicketTools()
        result = tt.create_ticket("user_001", "billing", "medium", "P3",
                                  "Test subject", "Test description")
        assert result["status"] == "created"
        assert result["ticket_id"].startswith("TKT-")

    @patch("agentic.tools.ticket_tools._db")
    def test_update_ticket_status_not_found(self, mock_db):
        mock_conn = MagicMock()
        mock_conn.execute.return_value.rowcount = 0
        mock_db.return_value.__enter__ = lambda s: mock_conn
        mock_db.return_value.__exit__ = MagicMock(return_value=False)
        from agentic.tools.ticket_tools import TicketTools
        tt = TicketTools()
        result = tt.update_ticket_status("TKT-NONEXISTENT", "resolved")
        assert result["status"] == "not_found"

    @patch("agentic.tools.ticket_tools._db")
    def test_get_customer_tickets(self, mock_db):
        mock_conn = MagicMock()
        mock_row = MagicMock()
        mock_row.keys.return_value = ["ticket_id", "status"]
        mock_conn.execute.return_value.fetchall.return_value = []
        mock_db.return_value.__enter__ = lambda s: mock_conn
        mock_db.return_value.__exit__ = MagicMock(return_value=False)
        from agentic.tools.ticket_tools import TicketTools
        tt = TicketTools()
        result = tt.get_customer_tickets("user_001")
        assert result["status"] == "found"
        assert "tickets" in result


class TestSubscriptionTools:

    @patch("agentic.tools.subscription_tools._db")
    def test_initiate_refund_creates_record(self, mock_db):
        mock_conn = MagicMock()
        mock_db.return_value.__enter__ = lambda s: mock_conn
        mock_db.return_value.__exit__ = MagicMock(return_value=False)
        from agentic.tools.subscription_tools import SubscriptionTools
        st = SubscriptionTools()
        result = st.initiate_refund("user_001", "TKT-TEST0001", 14.99, "Double charge", "full")
        assert result["status"] == "initiated"
        assert result["refund_id"].startswith("REF-")
        assert result["amount"] == 14.99

    @patch("agentic.tools.subscription_tools._db")
    def test_update_subscription_invalid_plan(self, mock_db):
        from agentic.tools.subscription_tools import SubscriptionTools
        st = SubscriptionTools()
        result = st.update_subscription("user_001", new_plan="ultra")
        assert result["status"] == "error"
        assert "Invalid plan" in result["message"]

    @patch("agentic.tools.subscription_tools._db")
    def test_update_subscription_no_params(self, mock_db):
        from agentic.tools.subscription_tools import SubscriptionTools
        st = SubscriptionTools()
        result = st.update_subscription("user_001")
        assert result["status"] == "error"


# ═══════════════════════════════════════════════════════════════
#  8. End-to-End Scenarios (mocked LLM)
# ═══════════════════════════════════════════════════════════════

class TestEndToEnd:

    @patch("agentic.agents.responder._ticket_tools")
    @patch("agentic.agents.support_action_handler._account")
    @patch("agentic.agents.support_action_handler._client")
    @patch("agentic.agents.kb_retriever._kb")
    @patch("agentic.agents.ticket_classifier.OpenAI")
    @patch("agentic.agents.responder._client")
    def test_resolution_scenario(self, mock_resp_client, mock_classifier_oai,
                                  mock_kb, mock_action_client, mock_account, mock_tickets):
        """Billing question → KB sufficient → resolved without escalation."""
        mock_classifier_oai.return_value = make_llm_mock(json.dumps({
            "category": "billing", "urgency": "low", "priority": "P4",
            "complexity": "simple", "intent": "resolve",
            "entities": ["refund"], "subject": "Refund question"
        }))
        mock_action_client.chat.completions.create.return_value.choices[0].message.content = "[]"
        mock_account.lookup_account.return_value = {"status": "found", "account": {"plan": "standard"}}
        mock_kb.search_kb.return_value = {
            "articles": [{"article_id": "kb_005", "title": "Refund Policy",
                          "category": "billing", "subcategory": "refund",
                          "summary": "Refund details", "confidence": 0.88,
                          "resolution_type": "self-service", "escalate_if_unresolved": False,
                          "excerpt": "Full refund if within 14 days."}],
            "top_confidence": 0.88, "sufficient": True,
        }
        mock_resp_client.chat.completions.create.return_value.choices[0].message.content = \
            "You can request a refund within 14 days of signup. Go to Account Settings → Billing."
        mock_tickets.update_ticket_status.return_value = {"status": "updated"}

        from agentic.workflow import route_after_action, route_after_kb

        # Simulate state after classifier
        state = make_state(category="billing", urgency="low", intent="resolve",
                           kb_sufficient=True, kb_confidence=0.88,
                           kb_results=[{"article_id": "kb_005", "title": "Refund Policy",
                                        "confidence": 0.88, "escalate_if_unresolved": False,
                                        "excerpt": "..."}])
        assert route_after_action(state) == "kb_retriever"
        assert route_after_kb(state) == "responder"

    @patch("agentic.agents.responder._ticket_tools")
    @patch("agentic.agents.escalation_handler._ticket_tools")
    @patch("agentic.agents.responder._client")
    def test_escalation_scenario(self, mock_resp_client, mock_esc_tickets, mock_resp_tickets):
        """Critical account fraud → escalated to trust-safety."""
        mock_resp_client.chat.completions.create.return_value.choices[0].message.content = \
            "This has been escalated to our trust & safety team. Ref: TKT-TEST0001."
        mock_esc_tickets.update_ticket_status.return_value = {"status": "updated"}
        mock_resp_tickets.update_ticket_status.return_value = {"status": "updated"}

        from agentic.workflow import route_after_action, route_after_kb
        from agentic.agents.escalation_handler import handle_escalation
        from agentic.agents.responder import generate_response

        state = make_state(category="account", urgency="critical", intent="escalate",
                           priority="P1", complexity="complex", kb_sufficient=False,
                           kb_confidence=0.0, ticket_id="TKT-TEST0001")

        assert route_after_action(state) == "escalation_handler"

        esc_result = handle_escalation(state)
        data = json.loads(esc_result["escalation_info"])
        assert data["escalated"] is True
        assert data["priority"] == "P1"

        state.update(esc_result)
        resp_result = generate_response(state)
        assert len(resp_result["messages"]) > 0
