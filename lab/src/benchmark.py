from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

if hasattr(sys.stdout, "reconfigure"):  # Windows console/Tee-Object: in tiếng Việt không lỗi encode
    sys.stdout.reconfigure(encoding="utf-8")


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation) đúng thứ tự trong file."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("conversations", [])
    if not isinstance(data, list):
        raise ValueError(f"Unexpected dataset format in {path}")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có (hoặc expected rỗng).

    So khớp sau khi chuẩn hoá Unicode NFC + casefold.
    """

    if not expected:
        return 0
    answer_n = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in answer_n)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


UNKNOWN_MARKERS = ("chưa biết", "không biết", "chưa có thông tin")


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm chất lượng heuristic 0–5 (KHÔNG phải đánh giá ngữ nghĩa của model thật):

    - Recall (tối đa 3): 3 × recall_points  -> 0 / 1.5 / 3
    - Trả lời thẳng (1): câu trả lời không rỗng và không chứa cụm "chưa biết/không biết/chưa có thông tin"
    - Ngắn gọn (1): câu trả lời không rỗng và ≤ 80 token ước lượng (dataset yêu cầu style ngắn gọn)
    """

    if not (answer or "").strip():
        return 0.0
    score = 3 * recall_points(answer, expected)
    if not any(marker in _norm(answer) for marker in UNKNOWN_MARKERS):
        score += 1
    if estimate_tokens(answer) <= 80:
        score += 1
    return float(max(0, min(5, score)))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên toàn bộ conversation của một suite.

    - Mỗi conversation: nạp `turns` vào training thread riêng, rồi hỏi NGAY các câu recall;
      mỗi câu recall dùng một thread mới chưa có message.
    - `expected_contains` chỉ đi vào hàm chấm, không bao giờ đi vào agent.
    - Token/prompt/compaction cộng trên MỌI thread đã dùng (training + recall).
    - Memory growth = tổng file profile của mọi user trong suite (sau − trước).
    """

    users = list(dict.fromkeys(str(c["user_id"]) for c in conversations))
    size_before = sum(agent.memory_file_size(u) for u in users)
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []

    for index, conversation in enumerate(conversations):
        user_id = str(conversation["user_id"])
        conv_id = str(conversation.get("id", index))
        train_thread = f"{agent_name}:{conv_id}:train"
        threads.append(train_thread)
        for turn in conversation.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))
        for q_index, item in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{agent_name}:{conv_id}:recall:{q_index}"
            threads.append(recall_thread)
            answer = str(agent.reply(user_id, recall_thread, str(item["question"])).get("response", ""))
            expected = list(item.get("expected_contains", []))
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    size_after = sum(agent.memory_file_size(u) for u in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recalls) / len(recalls), 3) if recalls else 0.0,
        response_quality=round(sum(qualities) / len(qualities), 2) if qualities else 0.0,
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"]
    for row in rows:
        values = [
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def run_suite(title: str, dataset: Path, base_config) -> list[BenchmarkRow]:
    conversations = load_conversations(dataset)
    turns = sum(len(c.get("turns", [])) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    rows = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        # State tạm riêng cho từng agent của từng suite; tự dọn khi xong -> lần chạy sau luôn sạch.
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            config = replace(base_config, state_dir=Path(tmp))
            rows.append(run_agent_benchmark(name, cls(config, force_offline=True), conversations, config))
    print(f"## {title}")
    print(f"Dataset: {dataset.name} — {len(conversations)} conversation, {turns} lượt, {questions} câu recall")
    print(
        f"Config: compact_threshold_tokens={base_config.compact_threshold_tokens}, "
        f"compact_keep_messages={base_config.compact_keep_messages}, estimator=ceil(chars/4)"
    )
    print()
    print(format_rows(rows))
    print()
    return rows


def run_compact_ablation(dataset: Path, base_config) -> None:
    """Đối chứng compact: cùng Advanced, chỉ đổi ngưỡng compact (tắt hẳn / mặc định / thấp)."""

    conversations = load_conversations(dataset)
    rows = []
    for label, threshold in (("Advanced no-compact", 10**9), ("Advanced default", base_config.compact_threshold_tokens), ("Advanced threshold=300", 300)):
        with tempfile.TemporaryDirectory(prefix="day18-ablation-") as tmp:
            config = replace(base_config, state_dir=Path(tmp), compact_threshold_tokens=threshold)
            rows.append(run_agent_benchmark(label, AdvancedAgent(config, force_offline=True), conversations, config))
    print(f"## Compact ablation — {dataset.name}")
    print()
    print(format_rows(rows))
    print()


def main() -> None:
    """Chạy hai suite Standard và Long-Context Stress cho Baseline và Advanced.

    `python lab/src/benchmark.py --ablation` in thêm bảng đối chứng compact.
    """

    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.base_dir / "lab/raw-data"
    run_suite("Standard benchmark", data_dir / "conversations.json", config)
    run_suite("Long-Context Stress benchmark", data_dir / "advanced_long_context.json", config)
    if "--ablation" in sys.argv[1:]:
        run_compact_ablation(data_dir / "conversations.json", config)
        run_compact_ablation(data_dir / "advanced_long_context.json", config)


if __name__ == "__main__":
    main()
