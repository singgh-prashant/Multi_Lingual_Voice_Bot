from collections import deque
from .config import MAX_MEMORY_TURNS


class ConversationManager:
    """
    Keeps last N turns: {"user": "...", "bot": "..."} each.
    """

    def __init__(self, max_turns: int = MAX_MEMORY_TURNS):
        self.history = deque(maxlen=max_turns)

    def add_turn(self, user_text: str, bot_text: str) -> None:
        self.history.append({"user": user_text, "bot": bot_text})

    def get_context_str(self) -> str:
        parts = []
        for turn in self.history:
            parts.append(f"User: {turn['user']}\nBot: {turn['bot']}")
        return "\n\n".join(parts)



