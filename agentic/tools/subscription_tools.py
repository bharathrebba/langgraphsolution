"""
agentic/tools/subscription_tools.py

Real support operation tools backed by the database:
- Subscription lookup and updates
- Refund initiation and status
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


class SubscriptionTools:
    """Tools for subscription and refund management."""

    # ── get_subscription ──────────────────────────────────────────────────────

    @property
    def get_subscription_schema(self):
        return {
            "name": "get_subscription",
            "description": "Get full subscription details for a customer including plan, billing dates, and status.",
            "input_schema": {
                "type": "object",
                "properties": {"user_id": {"type": "string"}},
                "required": ["user_id"],
            },
        }

    def get_subscription(self, user_id: str) -> dict:
        with _db() as conn:
            row = conn.execute(
                "SELECT * FROM subscriptions WHERE user_id=?", (user_id,)
            ).fetchone()
        if not row:
            return {"status": "not_found", "message": "No subscription found for this user."}
        return {"status": "found", "subscription": dict(row)}

    # ── update_subscription ───────────────────────────────────────────────────

    @property
    def update_subscription_schema(self):
        return {
            "name": "update_subscription",
            "description": "Update a customer's subscription plan or auto-renewal setting.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "user_id":      {"type": "string"},
                    "new_plan":     {"type": "string", "description": "standard | premium | family"},
                    "auto_renew":   {"type": "boolean", "description": "Enable or disable auto-renewal"},
                },
                "required": ["user_id"],
            },
        }

    def update_subscription(self, user_id: str, new_plan: Optional[str] = None,
                            auto_renew: Optional[bool] = None) -> dict:
        if new_plan is None and auto_renew is None:
            return {"status": "error", "message": "Provide new_plan or auto_renew to update."}

        updates, params = [], []
        if new_plan:
            valid_plans = {"standard", "premium", "family"}
            if new_plan not in valid_plans:
                return {"status": "error", "message": f"Invalid plan. Choose from: {valid_plans}"}
            updates.append("plan=?")
            params.append(new_plan)
        if auto_renew is not None:
            updates.append("auto_renew=?")
            params.append(1 if auto_renew else 0)

        updates.append("updated_at=?")
        params.append(datetime.utcnow().isoformat())
        params.append(user_id)

        with _db() as conn:
            cursor = conn.execute(
                f"UPDATE subscriptions SET {', '.join(updates)} WHERE user_id=?", params
            )
            conn.commit()

        if cursor.rowcount == 0:
            return {"status": "not_found", "message": "No subscription found."}
        return {
            "status": "updated",
            "user_id": user_id,
            "new_plan": new_plan,
            "auto_renew": auto_renew,
            "message": "Subscription updated successfully.",
        }

    # ── initiate_refund ───────────────────────────────────────────────────────

    @property
    def initiate_refund_schema(self):
        return {
            "name": "initiate_refund",
            "description": "Initiate a refund request for a customer. Creates a refund record and updates ticket.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "user_id":    {"type": "string"},
                    "ticket_id":  {"type": "string"},
                    "amount":     {"type": "number", "description": "Refund amount in EUR"},
                    "reason":     {"type": "string", "description": "Reason for refund"},
                    "refund_type": {"type": "string", "description": "full | partial | credit"},
                },
                "required": ["user_id", "ticket_id", "amount", "reason", "refund_type"],
            },
        }

    def initiate_refund(self, user_id: str, ticket_id: str, amount: float,
                        reason: str, refund_type: str) -> dict:
        refund_id = f"REF-{uuid4().hex[:8].upper()}"
        now = datetime.utcnow().isoformat()
        with _db() as conn:
            conn.execute(
                """INSERT INTO refunds
                   (refund_id, user_id, ticket_id, amount, reason, refund_type, status, created_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (refund_id, user_id, ticket_id, amount, reason, refund_type, "pending", now)
            )
            conn.commit()
        return {
            "status": "initiated",
            "refund_id": refund_id,
            "amount": amount,
            "refund_type": refund_type,
            "message": f"Refund of €{amount:.2f} initiated. Processing time: 5-10 business days.",
            "processing_days": 10 if refund_type == "full" else 5,
        }

    # ── get_refund_status ─────────────────────────────────────────────────────

    @property
    def get_refund_status_schema(self):
        return {
            "name": "get_refund_status",
            "description": "Check the current status of a refund request.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "refund_id": {"type": "string", "description": "Refund ID (REF-XXXXXXXX)"},
                    "user_id":   {"type": "string", "description": "User ID (alternative lookup)"},
                },
            },
        }

    def get_refund_status(self, refund_id: Optional[str] = None,
                          user_id: Optional[str] = None) -> dict:
        with _db() as conn:
            if refund_id:
                rows = conn.execute(
                    "SELECT * FROM refunds WHERE refund_id=?", (refund_id,)
                ).fetchall()
            elif user_id:
                rows = conn.execute(
                    "SELECT * FROM refunds WHERE user_id=? ORDER BY created_at DESC LIMIT 5",
                    (user_id,)
                ).fetchall()
            else:
                return {"status": "error", "message": "Provide refund_id or user_id."}
        refunds = [dict(r) for r in rows]
        if not refunds:
            return {"status": "not_found", "message": "No refunds found."}
        return {"status": "found", "refunds": refunds}

    def run(self, tool_name: str, tool_input: dict):
        return {
            "get_subscription": lambda i: self.get_subscription(**i),
            "update_subscription": lambda i: self.update_subscription(**i),
            "initiate_refund": lambda i: self.initiate_refund(**i),
            "get_refund_status": lambda i: self.get_refund_status(**i),
        }[tool_name](tool_input)
