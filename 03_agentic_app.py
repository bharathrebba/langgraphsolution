"""
03_agentic_app.py — CultPass Support Ticket Agent

Usage:
    python 03_agentic_app.py
    python 03_agentic_app.py --user-id user_001
    python 03_agentic_app.py --user-id user_002 --thread-id session_abc

Required .env:
    OPENAI_API_KEY   = voc-xxxx...
    OPENAI_BASE_URL  = https://openai.vocareum.com/v1
"""

import argparse, os, sys, uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Load env BEFORE importing any OpenAI-dependent modules
from dotenv import load_dotenv
load_dotenv(dotenv_path=_ROOT / ".env", override=True)

api_key  = os.getenv("OPENAI_API_KEY", "")
base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

if not api_key:
    print("ERROR: OPENAI_API_KEY not set. Add it to your .env file.")
    sys.exit(1)

print(f"[config] API key : {api_key[:12]}{'*'*10}")
print(f"[config] Base URL: {base_url}")

from agentic.workflow import chat
from utils import chat_interface


def main():
    parser = argparse.ArgumentParser(description="CultPass Support Ticket Agent")
    parser.add_argument("--user-id",   default="default_user",
                        help="Customer user ID (default: default_user)")
    parser.add_argument("--thread-id", default=None,
                        help="Session thread ID (auto-generated if not set)")
    args = parser.parse_args()

    thread_id = args.thread_id or f"session_{uuid.uuid4().hex[:8]}"

    print("\n" + "=" * 62)
    print("   🎫  CultPass Customer Support Agent")
    print("=" * 62)
    print(f"   User:    {args.user_id}")
    print(f"   Session: {thread_id}")
    print("=" * 62)

    def _chat(message: str) -> str:
        return chat(user_message=message,
                    user_id=args.user_id,
                    thread_id=thread_id)

    chat_interface(_chat)


if __name__ == "__main__":
    main()
