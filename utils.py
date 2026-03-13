"""
utils.py — Chat interface for the CultPass Support Ticket Agent.
"""

HELP_TEXT = """
─────────────────────────────────────────────────────────
 CultPass Support Agent — Tips
─────────────────────────────────────────────────────────
 Try messages like:
   • "I want to cancel my subscription and get a refund"
   • "My account has been suspended, what do I do?"
   • "The museum QR code was rejected"
   • "I was charged twice this month"
   • "How do I upgrade to Premium?"
   • "I need to speak to a human agent"

 Type 'quit' or 'exit' to end the session.
─────────────────────────────────────────────────────────
"""


def chat_interface(chat_fn):
    """Run an interactive CLI loop calling chat_fn(user_message) -> str."""
    print(HELP_TEXT)
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Thank you for contacting CultPass Support. Goodbye!")
            break
        if user_input.lower() == "help":
            print(HELP_TEXT)
            continue

        print("\nAgent: ", end="", flush=True)
        try:
            response = chat_fn(user_input)
            print(response)
        except Exception as e:
            print(f"[Error: {e}]")
        print()
