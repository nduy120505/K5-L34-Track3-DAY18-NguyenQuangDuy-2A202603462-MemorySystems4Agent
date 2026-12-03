from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    is_recall_request,
)
from model_provider import build_chat_model


SYSTEM_PROMPT = (
    "Bạn là trợ lý tiếng Việt có bộ nhớ. Dùng User.md cho fact dài hạn, summary cho lịch sử cũ "
    "và recent messages cho ngữ cảnh gần nhất."
)
ADVANCED_UNKNOWN = "Hồ sơ của bạn chưa có thông tin này"


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, set[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response", "prompt_tokens", "mode", "profile_updates"}`.

        Live mode (bonus) không được triển khai nên luôn chạy đường offline xác định.
        """

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, ()))

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        """Khoá compact memory gồm cả user: hai user dùng trùng tên thread không thấy lịch sử của nhau."""

        key = f"{user_id}\x1f{thread_id}"
        self._thread_keys.setdefault(thread_id, set()).add(key)
        return key

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1-2. Trích fact ổn định và ghi vào User.md (câu hỏi/nhiễu bị extractor bỏ qua).
        updates = self.profile_store.upsert_facts(user_id, extract_profile_updates(message))
        # 3. Đưa message vào compact memory (có thể kích hoạt compact).
        key = self._memory_key(user_id, thread_id)
        self.compact_memory.append(key, "user", message)
        # 4. Đo prompt của lượt này: system + User.md + summary + recent (đã gồm message hiện tại).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        # 5. Sinh câu trả lời xác định từ hồ sơ bền vững.
        response = self._offline_response(user_id, thread_id, message)
        if updates and not is_recall_request(message):
            response = "Đã cập nhật hồ sơ: " + "; ".join(f"{PROFILE_FIELDS[k]} → {v}" for k, v in updates.items()) + "."
        # 6. Lưu câu trả lời và cộng counter.
        self.compact_memory.append(key, "assistant", response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline", "profile_updates": updates}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        ctx = self.compact_memory.context(self._memory_key(user_id, thread_id))
        return (
            estimate_tokens(SYSTEM_PROMPT)
            + estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(str(ctx["summary"]))
            + sum(estimate_tokens(m["content"]) for m in ctx["messages"])  # type: ignore[union-attr]
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        if not is_recall_request(message):
            return "Đã ghi nhận."
        # Chỉ đọc giá trị HIỆN HÀNH trong User.md -> không liệt kê fact cũ đã bị đính chính.
        return answer_from_facts(message, self.profile_store.facts(user_id), ADVANCED_UNKNOWN)

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: KHÔNG thực hiện trong bài nộp này (xem báo cáo).

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError("Live mode is not implemented in this submission.")
