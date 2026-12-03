from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates, is_recall_request, merge_facts
from model_provider import build_chat_model


SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn dựa trên lịch sử hội thoại."
BASELINE_UNKNOWN = "Mình chưa biết thông tin này trong cuộc trò chuyện hiện tại"


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A (đối chứng).

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response", "prompt_tokens", "mode"}`.

        Live mode (bonus) không được triển khai trong bài này nên luôn đi đường offline xác định.
        """

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _thread_facts(self, session: SessionState) -> dict[str, str]:
        """Within-session memory: chỉ đọc lại các message người dùng của CHÍNH thread này."""

        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts = merge_facts(facts, extract_profile_updates(item["content"]))
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt của lượt này = system + TOÀN BỘ lịch sử thread (đã gồm message hiện tại đúng một lần).
        prompt_tokens = estimate_tokens(SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in session.messages)

        if is_recall_request(message):
            response = answer_from_facts(message, self._thread_facts(session), BASELINE_UNKNOWN)
        else:
            response = "Đã ghi nhận trong cuộc trò chuyện này."

        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: KHÔNG thực hiện trong bài nộp này (xem báo cáo)."""

        raise NotImplementedError("Live mode is not implemented in this submission.")
