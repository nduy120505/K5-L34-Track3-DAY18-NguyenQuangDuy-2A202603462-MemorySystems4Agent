from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập cho test: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    base = load_config(tmp_path)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("minh") == ""
    assert store.file_size("minh") == 0

    path = store.write_text("minh", "- Nơi ở hiện tại: Cần Thơ\n- Ghi chú: Cần Thơ\n")
    assert path.name == "User.md" and path.exists()
    assert store.read_text("minh") == "- Nơi ở hiện tại: Cần Thơ\n- Ghi chú: Cần Thơ\n"

    # edit chỉ thay lần xuất hiện đầu tiên
    assert store.edit_text("minh", "Cần Thơ", "Vũng Tàu") is True
    assert store.read_text("minh") == "- Nơi ở hiện tại: Vũng Tàu\n- Ghi chú: Cần Thơ\n"
    assert store.edit_text("minh", "không có", "x") is False
    assert store.file_size("minh") == len(store.read_text("minh").encode("utf-8"))

    # upsert có cấu trúc: correction sửa đúng dòng, không thêm dòng trùng
    store.upsert_facts("khoa", {"location": "Đà Lạt", "name": "Khoa"})
    store.upsert_facts("khoa", {"location": "Quy Nhơn"})
    text = store.read_text("khoa")
    assert "Nơi ở hiện tại: Quy Nhơn" in text and "Đà Lạt" not in text
    assert text.count("Nơi ở hiện tại") == 1
    assert store.facts("khoa") == {"name": "Khoa", "location": "Quy Nhơn"}

    # hai user khác nhau không đụng file nhau; ID nguy hiểm không thoát khỏi root
    assert store.read_text("minh").startswith("- Nơi ở hiện tại: Vũng Tàu")
    assert store.path_for("a/b") != store.path_for("a_b")
    assert store.path_for("../../etc").resolve().is_relative_to(store.root_dir.resolve())


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("t", "user", "Mình tên là Bảo Châu. Mình đang sống ở Cần Thơ.")
    assert manager.compaction_count("t") == 0  # chưa vượt ngưỡng -> chưa compact

    long_messages = [f"Ghi chép dài về pipeline dữ liệu số {i}. " * 8 for i in range(12)]
    for text in long_messages:
        manager.append("t", "user", text)

    ctx = manager.context("t")
    assert manager.compaction_count("t") >= 2
    assert ctx["compactions"] == manager.compaction_count("t")
    # recent giữ nguyên văn, đúng thứ tự
    assert ctx["messages"] == [{"role": "user", "content": t} for t in long_messages[-2:]]
    # summary kế thừa fact từ message đầu tiên dù đã compact nhiều lần
    facts_line = next(line for line in ctx["summary"].splitlines() if line.startswith("Facts:"))
    assert "tên=bảo châu" in norm(facts_line) and "nơi ở hiện tại=cần thơ" in norm(facts_line)
    # summary ngắn hơn phần lịch sử bị thay thế
    replaced = "Mình tên là Bảo Châu. Mình đang sống ở Cần Thơ." + "".join(long_messages[:-2])
    assert estimate_tokens(ctx["summary"]) < estimate_tokens(replaced)
    # thread khác độc lập
    assert manager.compaction_count("other") == 0 and manager.context("other")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply("thao", "day1", "Chào bạn, mình tên là Phương Thảo.")
        agent.reply("thao", "day1", "Mình ở Hải Phòng và làm data scientist.")
        agent.reply("thao", "day1", "Mình không còn ở Hải Phòng nữa, giờ mình chuyển sang sống ở Bắc Ninh.")
        agent.reply("thao", "day1", "Seoul chỉ là nơi đi công tác tuần trước thôi.")

    # Baseline nhớ trong cùng thread nhưng quên ở thread mới
    assert "phương thảo" in norm(baseline.reply("thao", "day1", "Mình tên gì?")["response"])
    fresh_base = norm(baseline.reply("thao", "day2", "Mình tên gì và đang ở đâu?")["response"])
    assert "phương thảo" not in fresh_base and "bắc ninh" not in fresh_base
    assert baseline.memory_file_size("thao") == 0

    # Advanced: tạo instance mới từ cùng state_dir, hỏi trong thread mới
    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("thao", "day2", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"])
    assert "phương thảo" in answer and "bắc ninh" in answer and "data scientist" in answer
    assert "hải phòng" not in answer and "seoul" not in answer

    # user khác không thấy hồ sơ của Thảo
    other = norm(restarted.reply("quan", "q1", "Mình tên gì?")["response"])
    assert "phương thảo" not in other


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("long", "t", "Mình tên là Gia Huy.")
    baseline.reply("long", "t", "Mình tên là Gia Huy.")
    per_turn_adv = []
    for i in range(30):
        text = f"Lượt {i}: mô tả rất dài về log hệ thống, cảnh báo và số liệu vận hành. " * 6
        baseline.reply("long", "t", text)
        per_turn_adv.append(advanced.reply("long", "t", text)["prompt_tokens"])

    assert advanced.compaction_count("long") == 0  # counter theo thread_id
    assert advanced.compaction_count("t") > 0
    assert 0 < advanced.prompt_token_usage("t") < baseline.prompt_token_usage("t") / 3
    # prompt mỗi lượt của Advanced bị chặn (không tăng tuyến tính theo độ dài thread)
    assert max(per_turn_adv[-10:]) <= max(per_turn_adv[:10]) * 1.5
    # nén nhưng vẫn nhớ fact từ đầu thread
    assert "gia huy" in norm(advanced.reply("long", "t", "Mình tên gì?")["response"])


# ---------------------------------------------------------------------------
# Ca bổ sung ngoài dataset
# ---------------------------------------------------------------------------


def test_extraction_rejects_questions_and_interrogative_values() -> None:
    # Câu yêu cầu nhắc lại không có dấu "?" vẫn không được lưu thành fact (lỗi đã gặp: "Thú cưng: gì")
    assert extract_profile_updates("Nhắc lại giúp mình: tên, món ăn yêu thích và mình nuôi con gì.") == {}
    assert extract_profile_updates("Bạn thử nhớ lại xem đồ uống yêu thích của mình là gì.") == {}
    assert extract_profile_updates("Mình nuôi một bé mèo tên Mướp.")["pet"] == "mèo tên Mướp"


def test_profession_correction_and_joke() -> None:
    facts = extract_profile_updates(
        "Mình không còn làm frontend developer nữa, giờ chuyển sang data engineer. "
        "Hay là làm product manager nhỉ, đùa thôi."
    )
    assert facts["profession"] == "data engineer"
    assert extract_profile_updates("Nếu ai hỏi thì đừng nói mình là product manager nhé.") == {}


def test_baseline_counts_every_turn(tmp_path: Path) -> None:
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    total = prompt = 0
    for message in ("Xin chào", "Mình tên là Hà.", "Mình tên gì?"):
        result = agent.reply("ha", "t", message)
        total += estimate_tokens(message) + estimate_tokens(result["response"])
        prompt += result["prompt_tokens"]
    assert agent.token_usage("t") == total
    assert agent.prompt_token_usage("t") == prompt
    # lượt 3 xử lý lại toàn bộ lịch sử: prompt lượt cuối >= tổng mọi message trước đó
    assert result["prompt_tokens"] >= total - estimate_tokens(result["response"])
