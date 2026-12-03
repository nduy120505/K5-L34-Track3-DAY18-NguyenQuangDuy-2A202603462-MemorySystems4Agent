from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng danh sách: fact mới được cộng dồn (union) thay vì ghi đè.
LIST_FIELDS = {"response_style", "interests"}
LIST_SEP = ", "
MAX_LIST_ITEMS = 12
# Từ tiếng Việt viết không dấu trùng chữ ASCII; không được coi là từ khoá kỹ thuật/nghề.
VI_ASCII_WORDS = {
    "sang", "giờ", "nghe", "tin", "cho", "con", "anh", "em", "ban", "thanh", "nay", "hay", "the", "thi",
    "ma", "no", "cach", "kieu", "style", "chi", "tim", "xem", "ghi", "doc", "lam", "la", "hon", "nen",
}

PROFILE_HEADER = "# User.md\n\n## Stable facts\n"


# ---------------------------------------------------------------------------
# Token estimator (dùng chung cho cả hai agent và benchmark)
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token: ceil(số ký tự sau khi chuẩn hoá NFC + gộp khoảng trắng / 4).

    - Chuỗi rỗng/chỉ có khoảng trắng -> 0.
    - Chuỗi có nội dung -> số nguyên dương (tối thiểu 1).
    - Xác định: cùng input luôn cùng output, không phụ thuộc tokenizer ngoài.
    """

    cleaned = normalize_text(text or "")
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


# ---------------------------------------------------------------------------
# Persistent profile: một User.md cho mỗi user
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"[A-Za-z0-9_\-]{1,64}")


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: `<root_dir>/<slug>/User.md`.

    - ID "an toàn" (chữ/số/_/-) dùng nguyên văn làm tên thư mục.
    - ID khác được slug hoá và gắn thêm 10 ký tự sha1 của ID gốc, nên hai ID hợp lệ khác
      nhau không bao giờ dùng chung file (ví dụ `a/b` và `a_b`) và không thể thoát khỏi root.
    - Đọc/ghi theo byte UTF-8 để không bị Windows tự đổi `\\n` -> `\\r\\n`.
    """

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        if _SAFE_ID.fullmatch(user_id):
            slug = user_id
        else:
            base = re.sub(r"[^A-Za-z0-9_\-]+", "_", user_id).strip("_")[:40] or "user"
            digest = hashlib.sha1(user_id.encode("utf-8")).hexdigest()[:10]
            slug = f"{base}-{digest}"
        root = self.root_dir.resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):  # phòng thủ thêm, slug đã không chứa / \ ..
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((content or "").encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # -- helpers có cấu trúc ------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> dict[str, str]:
        """Gộp fact mới vào User.md; trả về các field thực sự thay đổi.

        Field đã có -> sửa đúng dòng đó bằng `edit_text` (giữ nguyên phần còn lại của file).
        Field chưa có -> thêm dòng mới ở cuối.
        """

        if not updates:
            return {}
        current = self.facts(user_id)
        merged = merge_facts(current, updates)
        changed = {k: v for k, v in merged.items() if current.get(k) != v}
        if not changed:
            return {}
        text = self.read_text(user_id)
        if not text.strip():
            text = PROFILE_HEADER
            self.write_text(user_id, text)
        for key, value in changed.items():
            new_line = _profile_line(key, value)
            if key in current:
                self.edit_text(user_id, _profile_line(key, current[key]), new_line)
            else:
                text = self.read_text(user_id)
                sep = "" if text.endswith("\n") else "\n"
                self.write_text(user_id, f"{text}{sep}{new_line}\n")
        return changed


def _profile_line(key: str, value: str) -> str:
    return f"- {PROFILE_FIELDS[key]}: {value}"


_LABEL_TO_FIELD = {label: key for key, label in PROFILE_FIELDS.items()}
_PROFILE_LINE = re.compile(r"^- (?P<label>[^:\n]+): (?P<value>.+)$", re.MULTILINE)


def parse_profile(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for match in _PROFILE_LINE.finditer(unicodedata.normalize("NFC", text or "")):
        key = _LABEL_TO_FIELD.get(match.group("label").strip())
        if key:
            facts[key] = match.group("value").strip()
    return facts


def render_profile(facts: dict[str, str]) -> str:
    lines = [_profile_line(k, facts[k]) for k in PROFILE_FIELDS if facts.get(k)]
    return PROFILE_HEADER + "".join(line + "\n" for line in lines)


def _split_list(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split(LIST_SEP) if item.strip()]


def merge_facts(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """Fact đơn (tên, nơi ở, nghề...) -> giá trị mới ghi đè (correction).
    Fact danh sách (style, interests) -> union theo thứ tự, bỏ trùng, giữ tối đa MAX_LIST_ITEMS mới nhất.
    """

    merged = dict(old)
    for key, value in new.items():
        if not value:
            continue
        if key in LIST_FIELDS and merged.get(key):
            items = _split_list(merged[key])
            seen = {_norm(i) for i in items}
            for item in _split_list(value):
                if _norm(item) in seen:  # nhắc lại -> đưa về cuối (mới nhất), tránh bị cắt
                    items = [i for i in items if _norm(i) != _norm(item)]
                items.append(item)
                seen.add(_norm(item))
            # "3 bullet" bao hàm "bullet" -> bỏ bản chung chung
            if any(re.fullmatch(r"\d+\s*bullet", _norm(i)) for i in items):
                items = [i for i in items if _norm(i) != "bullet"]
            merged[key] = LIST_SEP.join(items[-MAX_LIST_ITEMS:])
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Extraction: câu khẳng định -> fact ổn định
# ---------------------------------------------------------------------------

_QUESTION_MARKERS = re.compile(
    r"\?|\blà gì\b|\bgì\b(?=[\s.!]*$)|\bcon gì\b|\bở đâu\b|\blà ai\b|\bbao nhiêu\b|\bthế nào\b|\bphải không\b"
    r"|nhắc lại giúp|^\W*(?:hãy\s+)?nhắc lại\b(?!\s+(?:lần cuối|ngắn))",
)
# Dấu hiệu một mệnh đề KHÔNG khẳng định fact hiện tại: phủ định, quá khứ, giả định, nhiễu.
_NEGATIVE_CLAUSE = re.compile(
    r"\bkhông còn\b|\bkhông phải\b|\bkhông sống\b|\bkhông ở\b|\bkhông làm\b|\bđừng\b|\bchỉ là\b"
    r"|\bđùa\b|\bhay là\b|\bcũ\b|\btrước đây\b|\btrước đó\b|\blúc đầu\b|\bban đầu\b|\btừng\b"
    r"|\bđi họp\b|\bra họp\b|\bcông tác\b|\bdu lịch\b|\bnếu\b|\bgiả sử\b"
)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s+chứ\s+|\s+nhưng\s+|\s+mặc dù\s+|\s+dù\s+|\s+song\s+")
_LOCATION_PREFIX = re.compile(
    r"(?:\bở|\btại|\bsang(?: sống ở)?|\bchuyển (?:đến|tới|về|ra|vào)|\bnơi ở(?: hiện tại)?(?: của mình)?(?: là)?)\s*$"
)
_ROLE_NOUNS = (
    "engineer|developer|manager|scientist|designer|analyst|architect|researcher|consultant|"
    "tester|lead|founder|intern"
)
_ROLE_EN = re.compile(
    r"(?<![\w-])((?:[A-Za-z][A-Za-z0-9\-\.+/]*\s+){0,2}(?:" + _ROLE_NOUNS + r"))\b", re.IGNORECASE
)
_ROLE_VI = re.compile(
    r"\b(giáo viên|bác sĩ|y tá|kế toán|luật sư|lập trình viên|sinh viên|nhà thiết kế|kỹ sư(?: [\wÀ-ỹ]+){0,2})\b"
)
_ROLE_CONTEXT = re.compile(r"(?:\blàm(?: nghề)?|\blà|\bsang|\bnghề(?: nghiệp)?(?: của mình)?(?: vẫn)?(?: là)?|\bthành)\s*$")
_NAME_TRIGGER = re.compile(
    r"(?:\b(?:mình|tôi|em|tớ) tên(?: là)?|\btên (?:của )?(?:mình|tôi|em|tớ) là)\s+", re.IGNORECASE
)
_STYLE_TRIGGER = re.compile(r"trả lời|giải thích|style|trình bày|văn phong")
_STYLE_VOCAB = re.compile(
    r"\d+\s*bullet|bullet|ngắn gọn|ví dụ thực tế|ví dụ thực chiến|trade-off|có cấu trúc|rõ ý|chi tiết|định lượng|từng bước"
)
_INTEREST_TRIGGER = re.compile(
    r"(?<!không )(?<!yêu )(?<!ưa )(?<!giải )(?<!thích )\b(?:thích|quan tâm(?: nhiều)?(?: đến| tới| về)?|đang học(?: thêm)?(?: về)?|đang đọc(?: về)?|ôn lại)\s+(.+)"
)
_DRINK_WORDS = re.compile(r"^(?:cà phê|trà|sinh tố|nước ép|nước|bia|sữa|matcha|cacao|soda)\b")
_DRINK_PAT = re.compile(
    r"đồ uống (?:yêu thích|ưa thích|ruột|quen thuộc)(?: của (?:mình|tôi|em))?(?:\s+(?:vẫn\s+)?là|\s*:)\s*(.+)"
)
_FOOD_PAT = re.compile(
    r"món(?: ăn)? (?:yêu thích|ưa thích|ruột|khoái khẩu)(?: của (?:mình|tôi|em))?(?:\s+(?:vẫn\s+)?là|\s*:)\s*(.+)"
)
_PET_PAT = re.compile(r"(?<!không )\bnuôi\s+(?:một\s+)?(?:bé|con|chú|cô|em)?\s*(.+)")
_VALUE_CUT = re.compile(r"[.,;!?]|\s+(?:như|nhưng|vì|để|và thấy|mỗi)\s+")


def _is_question(sentence: str) -> bool:
    return bool(_QUESTION_MARKERS.search(_norm(sentence)))


_INTERROGATIVE_VALUE = re.compile(r"^(?:gì|nào|đâu|ai|bao nhiêu)$|\bgì$")


def _cut_value(text: str) -> str:
    value = _VALUE_CUT.split(text, maxsplit=1)[0].strip()
    # Lưới an toàn: không bao giờ lưu từ để hỏi làm giá trị fact ("Thú cưng: gì").
    return "" if _INTERROGATIVE_VALUE.search(_norm(value)) else value


def _extract_name(sentence: str) -> str | None:
    match = _NAME_TRIGGER.search(sentence)
    if not match:
        return None
    tokens: list[str] = []
    for raw in sentence[match.end():].split():
        word = raw.strip(".,;:!?\"'()")
        if not word or not word[0].isupper():
            break
        tokens.append(word)
        if raw != word or len(tokens) == 4:
            break
    return " ".join(tokens) or None


def _extract_location(sentence: str) -> str | None:
    if re.match(r"\s*nếu\b", _norm(sentence)):
        return None
    found = None
    for clause in _CLAUSE_SPLIT.split(sentence):
        lowered = _norm(clause)
        if _NEGATIVE_CLAUSE.search(lowered):
            continue
        for name, _start in find_known_locations(clause):
            idx = lowered.find(_norm(name))
            if idx >= 0 and _LOCATION_PREFIX.search(lowered[:idx]):
                found = name
    return found


def _extract_profession(sentence: str) -> str | None:
    if re.match(r"\s*nếu\b", _norm(sentence)):
        return None
    found = None
    for clause in _CLAUSE_SPLIT.split(sentence):
        lowered = _norm(clause)
        if _NEGATIVE_CLAUSE.search(lowered):
            continue
        for pattern in (_ROLE_EN, _ROLE_VI):
            for match in pattern.finditer(clause):
                words = match.group(1).split()
                prefix = clause[: match.start()]
                # "sang MLOps engineer": "sang" là từ tiếng Việt viết ASCII -> trả về phần ngữ cảnh
                while len(words) > 1 and words[0].casefold() in VI_ASCII_WORDS:
                    prefix += " " + words.pop(0)
                if _ROLE_CONTEXT.search(_norm(prefix.rstrip())):
                    found = " ".join(words)
    return found


def _extract_style(sentence: str) -> str | None:
    lowered = _norm(sentence)
    if not _STYLE_TRIGGER.search(lowered):
        return None
    tags: list[str] = []
    for match in _STYLE_VOCAB.finditer(lowered):
        tag = re.sub(r"\s+", " ", match.group(0))
        if tag not in tags:
            tags.append(tag)
    if any(re.fullmatch(r"\d+ ?bullet", t) for t in tags):
        tags = [t for t in tags if t != "bullet"]
    return LIST_SEP.join(tags) or None


def _extract_interests(sentence: str) -> tuple[str | None, str | None]:
    """Trả về (interests, drink-từ-danh-sách-thích)."""

    match = _INTEREST_TRIGGER.search(sentence)
    if not match:
        return None, None
    if re.match(r"(?:hơn|là)\b", _norm(match.group(1))):
        return None, None
    tail = re.split(r"\s+(?:vì|để|hơn|nhưng|khi|nếu|cho đỡ)\s+|[.;!]", match.group(1), maxsplit=1)[0]
    items, drink = [], None
    for item in re.split(r",\s*|\s+và\s+|\s+hoặc\s+", tail):
        item = re.sub(r"^(?:và|cả|nhiều|đến|tới|về)\s+", "", item.strip())
        if not item:
            continue
        if _DRINK_WORDS.match(_norm(item)):
            drink = drink or item
            continue
        words = item.split()
        if words[0].casefold() in VI_ASCII_WORDS:
            continue
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-\.+#]*", words[0]) and len(words) <= 4:
            items.append(item)
    return (LIST_SEP.join(items) or None), drink


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định cho `User.md`.

    1. Tách câu; bỏ câu hỏi (dấu ?, "là gì", "ở đâu", "là ai"...).
    2. Với nơi ở/nghề nghiệp: tách mệnh đề theo dấu phẩy, "chứ", "nhưng", "dù"...; bỏ mệnh đề có
       dấu hiệu phủ định/quá khứ/giả định/nhiễu ("không còn", "lúc đầu", "chỉ là", "đi họp", "đùa",
       "nếu"...). Địa danh chỉ được coi là nơi ở khi đứng ngay sau "ở", "tại", "sang", "nơi ở là".
       Nghề chỉ được nhận khi đứng sau "làm", "là", "sang", "nghề".
    3. Câu sau trong cùng message ghi đè câu trước -> correction trong cùng lượt cũng đúng.
    """

    facts: dict[str, str] = {}
    for sentence in split_sentences(message or ""):
        if _is_question(sentence):
            continue
        lowered = _norm(sentence)
        found: dict[str, str] = {}

        name = _extract_name(sentence)
        if name:
            found["name"] = name
        location = _extract_location(sentence)
        if location:
            found["location"] = location
        profession = _extract_profession(sentence)
        if profession:
            found["profession"] = profession
        style = _extract_style(sentence)
        if style:
            found["response_style"] = style
        interests, listed_drink = _extract_interests(sentence)
        if interests:
            found["interests"] = interests
        if listed_drink:
            found["favorite_drink"] = listed_drink

        drink = _DRINK_PAT.search(lowered)
        if drink and _cut_value(sentence[drink.start(1):]):
            found["favorite_drink"] = _cut_value(sentence[drink.start(1):])
        food = _FOOD_PAT.search(lowered)
        if food and _cut_value(sentence[food.start(1):]):
            found["favorite_food"] = _cut_value(sentence[food.start(1):])
        pet = _PET_PAT.search(lowered)
        if pet and _cut_value(sentence[pet.start(1):]):
            found["pet"] = _cut_value(sentence[pet.start(1):])

        facts = merge_facts(facts, found)
    return facts


# ---------------------------------------------------------------------------
# Recall: dùng chung cho Baseline (fact trong thread) và Advanced (fact từ User.md)
# ---------------------------------------------------------------------------

_FIELD_QUERIES = {
    "name": r"\btên\b",
    "location": r"ở đâu|nơi ở|\bsống\b|đang ở|còn ở|địa điểm",
    "profession": r"\bnghề\b|làm gì|công việc",
    "response_style": r"style|kiểu trả lời|cách trả lời|trả lời như|văn phong",
    "interests": r"quan tâm|sở thích|thích gì",
    "favorite_drink": r"đồ uống|\buống\b",
    "favorite_food": r"món ăn|\bmón\b|\băn gì\b",
    "pet": r"\bnuôi\b|thú cưng|con gì|con vật",
}
_ABOUT_ME = r"là ai|về mình|tóm tắt|mô tả"
_RECALL_REQUEST = re.compile(r"(?:^|[.!:]\s*)(?:hãy\s+)?(?:nhắc lại|tóm tắt)|nhắc lại giúp|bạn (?:có )?biết")


def is_recall_request(message: str) -> bool:
    text = normalize_text(message)
    return any(_is_question(s) for s in split_sentences(text)) or bool(_RECALL_REQUEST.search(_norm(text)))


def requested_fields(message: str) -> list[str]:
    text = normalize_text(message)
    lowered = _norm(text)
    fields = []
    for key, pattern in _FIELD_QUERIES.items():
        if re.search(pattern, lowered):
            fields.append(key)
    # "Mình ở Huế không?" -> hỏi nơi ở (cần chữ hoa của địa danh nên dò trên bản gốc)
    if "location" not in fields and (re.search(r"\bở\s+[A-ZĐ]", text) or find_known_locations(text)):
        fields.append("location")
    if re.search(_ABOUT_ME, lowered) or not fields:
        for key in ("name", "profession", "interests"):
            if key not in fields:
                fields.append(key)
    return fields


def answer_from_facts(message: str, facts: dict[str, str], unknown: str) -> str:
    """Câu trả lời xác định: chỉ dùng giá trị hiện hành của các field được hỏi."""

    parts, missing = [], []
    for key in requested_fields(message):
        if facts.get(key):
            parts.append(f"{PROFILE_FIELDS[key]}: {facts[key]}")
        else:
            missing.append(PROFILE_FIELDS[key].lower())
    answer = "; ".join(parts)
    if missing and not parts:
        return f"{unknown} ({', '.join(missing)})."
    if missing:
        answer += f". Chưa có thông tin: {', '.join(missing)}"
    return answer + "."


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_TOPIC_TOKEN = re.compile(r"(?<![\w-])([A-ZĐ][\w\-]*\d[\w\-]*|[A-Z][A-Za-z0-9\-]*[A-Z0-9][A-Za-z0-9\-]*|[A-ZĐ][a-zà-ỹ]+(?:\s+[A-ZĐ0-9][\wà-ỹ]*)+)")
_TOPIC_STOP = {"mình", "bạn", "nếu", "đây", "trong", "tin", "chào", "điều", "với", "khi", "giờ", "nghề", "quay", "để", "tương", "ngoài", "thứ", "dài", "tạm", "ví", "đó", "còn", "lúc", "có", "trước", "sau", "mai", "hôm", "tối", "sáng", "chiều", "xong", "đặc", "phần", "con", "cái", "bởi", "nhắc", "món", "đồ", "buổi", "cuối", "tuần", "ở", "sang", "nhớ", "full", "điểm"}


def _topics(messages: list[dict[str, str]], limit: int = 8) -> list[str]:
    counts: dict[str, int] = {}
    order: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        for match in _TOPIC_TOKEN.finditer(normalize_text(message.get("content", ""))):
            token = match.group(1)
            if _norm(token.split()[0]) in _TOPIC_STOP:
                continue
            if token not in counts:
                order.append(token)
            counts[token] = counts.get(token, 0) + 1
    ranked = sorted(order, key=lambda t: (-counts[t], order.index(t)))
    return ranked[:limit]


def _shorten(text: str, limit: int = 60) -> str:
    text = normalize_text(text)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _summary_parts(messages: list[dict[str, str]], max_items: int) -> tuple[dict[str, str], list[str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        facts = merge_facts(facts, extract_profile_updates(message.get("content", "")))
        notes.append(_shorten(message.get("content", "")))
    return facts, _topics(messages), notes[-max_items:]


def _render_summary(facts: dict[str, str], topics: list[str], notes: list[str]) -> str:
    lines = []
    if facts:
        lines.append("Facts: " + "; ".join(f"{PROFILE_FIELDS[k]}={v}" for k, v in facts.items()))
    if topics:
        lines.append("Topics: " + ", ".join(topics))
    if notes:
        lines.append("Earlier: " + " | ".join(notes))
    return "\n".join(lines) or "Earlier: (không có nội dung người dùng)"


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic, có giới hạn độ dài:
    - `Facts`: fact ổn định trích từ các message người dùng (dùng cùng extractor với User.md)
    - `Topics`: tối đa 8 cụm viết hoa/có số xuất hiện nhiều (Artemis, X-59, WMO...)
    - `Earlier`: tối đa `max_items` đoạn trích ≤60 ký tự của các message người dùng gần nhất
    Câu trả lời của assistant không được đưa vào vì nó được sinh lại từ chính các fact trên.
    """

    return _render_summary(*_summary_parts(messages, max_items))


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Mỗi thread có state riêng: messages (recent), summary, compactions, + phần summary có cấu trúc.
    - Trigger: tổng token(summary + messages) > threshold_tokens VÀ còn nhiều hơn keep_messages message.
    - Khi compact: giữ nguyên văn `keep_messages` message cuối; phần cũ được tóm tắt và GỘP với summary
      trước đó (fact cũ được giữ, fact mới ghi đè, topic/note cộng dồn có giới hạn).
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    summary_items: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "_facts": {},
                "_topics": [],
                "_notes": [],
            }
        return self.state[thread_id]

    def tokens(self, thread_id: str) -> int:
        ctx = self.state.get(thread_id)
        if not ctx:
            return 0
        return estimate_tokens(str(ctx["summary"])) + sum(
            estimate_tokens(m["content"]) for m in ctx["messages"]  # type: ignore[union-attr]
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})  # type: ignore[union-attr]
        if self.tokens(thread_id) > self.threshold_tokens:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> None:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return
        old, recent = messages[: len(messages) - keep], messages[len(messages) - keep:]
        facts, topics, notes = _summary_parts(old, self.summary_items)
        merged_facts = merge_facts(thread["_facts"], facts)  # type: ignore[arg-type]
        merged_topics = list(dict.fromkeys([*thread["_topics"], *topics]))[-10:]  # type: ignore[misc]
        merged_notes = [*thread["_notes"], *notes][-self.summary_items:]  # type: ignore[misc]
        thread.update(
            messages=list(recent),
            _facts=merged_facts,
            _topics=merged_topics,
            _notes=merged_notes,
            summary=_render_summary(merged_facts, merged_topics, merged_notes),
            compactions=int(thread["compactions"]) + 1,
        )

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
