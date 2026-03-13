"""
agentic/tools/ticket_tools.py

Support ticket management: create, update status, query history.
MCP-style tool contract.
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent.parent
_EXT_DB = _ROOT / "data" / "external" / "external.db"


def _db():
    conn = sqlite3.connect(str(_EXT_DB))
    conn.row_factory = sqlite3.Row
    return conn


class TicketTools:
    """Tools for support ticket operations."""

    # ── create_ticket ─────────────────────────────────────────────────────────

    @property
    def create_ticket_schema(self):
        return {
            "name": "create_ticket",
            "description": "Create a new support ticket for a customer issue.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "user_id":     {"type": "string"},
                    "category":    {"type": "string", "description": "e.g. billing, access, technical, cancellation"},
                    "urgency":     {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                    "priority":    {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
                    "subject":     {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["user_id", "category", "urgency", "priority", "subject", "description"],
            },
        }

    def create_ticket(self, user_id: str, category: str, urgency: str,
                      priority: str, subject: str, description: str) -> dict:
        ticket_id = f"TKT-{uuid4().hex[:8].upper()}"
        now = datetime.utcnow().isoformat()
        with _db() as conn:
            conn.execute(
                """INSERT INTO tickets
                   (ticket_id, user_id, category, urgency, priority, status,
                    subject, description, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (ticket_id, user_id, category, urgency, priority,
                 "open", subject, description, now, now)
            )
            conn.commit()
        return {"status": "created", "ticket_id": ticket_id, "priority": priority, "urgency": urgency}

    # ── update_ticket_status ──────────────────────────────────────────────────

    @property
    def update_ticket_status_schema(self):
        return {
            "name": "update_ticket_status",
            "description": "Update the status of an existing ticket (e.g. resolved, escalated, pending).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "ticket_id":   {"type": "string"},
                    "new_status":  {"type": "string", "enum": ["open", "in_progress", "escalated", "resolved", "closed"]},
                    "resolution_note": {"type": "string", "description": "Summary of action taken"},
                },
                "required": ["ticket_id", "new_status"],
            },
        }

    def update_ticket_status(self, ticket_id: str, new_status: str, resolution_note: str = "") -> dict:
        now = datetime.utcnow().isoformat()
        with _db() as conn:
            cursor = conn.execute(
                "UPDATE tickets SET status=?, resolution_note=?, updated_at=? WHERE ticket_id=?",
                (new_status, resolution_note, now, ticket_id)
            )
            conn.commit()
        if cursor.rowcount == 0:
            return {"status": "not_found", "message": f"Ticket {ticket_id} not found."}
        return {"status": "updated", "ticket_id": ticket_id, "new_status": new_status}

    # ── get_ticket ────────────────────────────────────────────────────────────

    @property
    def get_ticket_schema(self):
        return {
            "name": "get_ticket",
            "description": "Retrieve a specific ticket by ID.",
            "input_schema": {
                "type": "object",
                "properties": {"ticket_id": {"type": "string"}},
                "required": ["ticket_id"],
            },
        }

    def get_ticket(self, ticket_id: str) -> dict:
        with _db() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
        if not row:
            return {"status": "not_found"}
        return {"status": "found", "ticket": dict(row)}

    # ── get_customer_tickets ──────────────────────────────────────────────────

    @property
    def get_customer_tickets_schema(self):
        return {
            "name": "get_customer_tickets",
            "description": "Get all support tickets for a customer.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string"},
                    "status":  {"type": "string", "description": "Filter by status (optional)"},
                },
                "required": ["user_id"],
            },
        }

    def get_customer_tickets(self, user_id: str, status: Optional[str] = None) -> dict:
        with _db() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM tickets WHERE user_id=? AND status=? ORDER BY created_at DESC",
                    (user_id, status)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tickets WHERE user_id=? ORDER BY created_at DESC LIMIT 10",
                    (user_id,)
                ).fetchall()
        tickets = [dict(r) for r in rows]
        return {"status": "found", "count": len(tickets), "tickets": tickets}

    def run(self, tool_name: str, tool_input: dict):
        return {
            "create_ticket": lambda i: self.create_ticket(**i),
            "update_ticket_status": lambda i: self.update_ticket_status(**i),
            "get_ticket": lambda i: self.get_ticket(**i),
            "get_customer_tickets": lambda i: self.get_customer_tickets(**i),
        }[tool_name](tool_input)
