"""
agentic/tools/account_tools.py

Support operations: customer account lookup and profile retrieval.
MCP-style tool contract.
"""

import sqlite3
import json
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent.parent
_EXT_DB = _ROOT / "data" / "external" / "external.db"


def _db():
    conn = sqlite3.connect(str(_EXT_DB))
    conn.row_factory = sqlite3.Row
    return conn


class AccountTools:
    """Tools for customer account operations."""

    # ── lookup_account ────────────────────────────────────────────────────────

    @property
    def lookup_account_schema(self):
        return {
            "name": "lookup_account",
            "description": "Look up a customer account by user_id or email. Returns account status, plan, and contact info.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "Customer user ID"},
                    "email":   {"type": "string", "description": "Customer email (alternative to user_id)"},
                },
            },
        }

    def lookup_account(self, user_id: str = None, email: str = None) -> dict:
        with _db() as conn:
            if user_id:
                row = conn.execute("SELECT * FROM customers WHERE user_id=?", (user_id,)).fetchone()
            elif email:
                row = conn.execute("SELECT * FROM customers WHERE email=?", (email,)).fetchone()
            else:
                return {"status": "error", "message": "Provide user_id or email."}
        if not row:
            return {"status": "not_found", "message": "No account found with provided details."}
        r = dict(row)
        r.pop("password_hash", None)  # never expose
        return {"status": "found", "account": r}

    # ── get_account_status ────────────────────────────────────────────────────

    @property
    def get_account_status_schema(self):
        return {
            "name": "get_account_status",
            "description": "Get the current status of a customer account (active, suspended, cancelled).",
            "input_schema": {
                "type": "object",
                "properties": {"user_id": {"type": "string"}},
                "required": ["user_id"],
            },
        }

    def get_account_status(self, user_id: str) -> dict:
        with _db() as conn:
            row = conn.execute(
                "SELECT user_id, email, account_status, plan, joined_date FROM customers WHERE user_id=?",
                (user_id,)
            ).fetchone()
        if not row:
            return {"status": "not_found"}
        return {"status": "found", "account_status": row["account_status"], "plan": row["plan"],
                "user_id": row["user_id"], "email": row["email"], "joined_date": row["joined_date"]}

    def run(self, tool_name: str, tool_input: dict):
        return {
            "lookup_account": lambda i: self.lookup_account(**i),
            "get_account_status": lambda i: self.get_account_status(**i),
        }[tool_name](tool_input)
