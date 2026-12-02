from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

from vi_text import split_sentences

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

# Các mẫu nhận diện lời tự khai, theo sau là giá trị cần lưu.
_PERSON = r"(?:mình|tôi|em)"
_FACT_PATTERNS = {
    "name": rf"\b(?:{_PERSON}\s+tên\s+(?:là\s+)?|tên\s+(?:của\s+)?{_PERSON}\s+là\s+)(.+)",
    "location": (
        rf"\b(?:{_PERSON}\s+(?:(?:đang|vẫn|hiện tại|hiện|mới|đã)\s+)*"
        r"(?:chuyển\s+(?:sang|đến|về)\s+)?(?:sống\s+)?ở\s+"
        rf"|không\s+còn\s+(?:sống\s+)?ở\s+[^,;]+[,;]\s*giờ\s+(?:{_PERSON}\s+)?"
        r"(?:(?:đang\s+)?(?:sống\s+)?ở\s+|chuyển\s+(?:sang|đến|về)\s+(?:sống\s+ở\s+|ở\s+)?))(.+)"
    ),
    "profession": (
        rf"\b(?:{_PERSON}\s+(?:(?:đang|vẫn|hiện tại)\s+)*làm\s+(?:nghề\s+)?(?!việc\b|thêm\b|ở\b)"
        rf"|(?:nghề(?: nghiệp)?|công việc)\s+(?:(?:hiện tại|của\s+{_PERSON})\s+)?(?:vẫn\s+)?là\s+"
        rf"|không\s+còn\s+làm\s+[^,;]+[,;]\s*giờ\s+(?:{_PERSON}\s+)?chuyển\s+sang\s+)(.+)"
    ),
    "response_style": (
        rf"(?:^|[,;:]\s*(?:và\s+)?)\s*{_PERSON}\s+(?:vẫn\s+)?muốn\s+"
        r"(?:bạn\s+)?(?:style\s+)?(?:câu\s+)?trả lời\s+(.+)"
    ),
    "interests": rf"\b{_PERSON}\s+(?:đang\s+)?quan tâm(?:\s+(?:nhiều|nhất))?\s+(?:đến|tới|về)\s+(.+)",
    "favorite_drink": rf"\bđồ uống\s+yêu thích\s+(?:của\s+{_PERSON}\s+)?là\s+(.+)",
    "favorite_food": rf"\bmón ăn\s+yêu thích\s+(?:của\s+{_PERSON}\s+)?là\s+(.+)",
    "pet": rf"\b{_PERSON}\s+(?:đang\s+)?nuôi\s+(.+)",
}
_CLAUSE_END = re.compile(
    rf"[,;]|\s+(?:chứ\s+không|nhưng|dù|để\b|và\s+(?:{_PERSON}\b|(?:đang\s+|hiện\s+)?làm\b))",
    re.IGNORECASE,
)
_QUESTION = re.compile(
    r"\?|^(?:(?:bạn|hãy)\s+)?(?:nhắc lại|nhớ lại)\b"
    r"|\b(?:ở đâu|là gì|tên gì|con gì|nghề gì|phải không|đúng không|có .* không)\b"
    r"|\bhay\b[^.!?]*\bnhỉ[.!]?$",
    re.IGNORECASE,
)
_NOISE = re.compile(r"\b(?:chỉ là (?:nơi|chỗ|câu đùa)|nói đùa|mình đùa|tôi đùa)\b", re.IGNORECASE)
_SELF_CORRECTION = re.compile(r"[,;]\s*à\s+không\b\s*[,;:]?\s*", re.IGNORECASE)
_SELF_PREDICATE = r"(?:(?:đang|vẫn|hiện(?:\s+tại)?|đã|mới)\s+)*(?:ở|sống\s+ở|làm|tên)\b"
_JOKE_RETRACTION = re.compile(r"(?:^|[,;]\s*)(?:chỉ\s+)?đùa\s+thôi[.!]*$", re.IGNORECASE)
_VISIT_TIME = re.compile(
    r"\b(?:hôm nay|tuần này|"
    r"(?:\d+|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín|mười|vài|mấy)\s+(?:ngày|đêm|tuần|giờ))\b",
    re.IGNORECASE,
)
_VISIT_PURPOSE = re.compile(r"\b(?:để|đi)\s+(?:dự|tham dự|họp|công tác)\b", re.IGNORECASE)
_UNCERTAIN = re.compile(
    r"\b(?:có lẽ|có thể|hình như|chắc là|chưa chắc|nghĩ là)\b", re.IGNORECASE,
)
# Nơi ở và nghề có thể đổi theo thời gian, còn tên không tự hết hạn.
DECAY_FIELDS = frozenset({"location", "profession"})
_OBSERVED_PREFIX = "observed_at."


def estimate_tokens(text: str) -> int:
    """TODO CP1: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """

    # Làm tròn lên để chuỗi có nội dung luôn được tính ít nhất một token.
    return (len(text.strip()) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # TODO CP1: slugify or sanitize the user id before building the file path.
        # Mã hóa ID để dấu phân cách đường dẫn và khác biệt hoa/thường không gây trùng hồ sơ.
        encoded_id = user_id.encode("utf-8")
        if not encoded_id or len(encoded_id) > 120:
            raise ValueError("User ID phải dài từ 1 đến 120 byte UTF-8.")
        path = self.root_dir / f"user-{encoded_id.hex()}" / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError("Đường dẫn hồ sơ nằm ngoài thư mục lưu trữ.")
        return path

    def read_text(self, user_id: str) -> str:
        # TODO CP1: return file content or an empty default markdown profile.
        try:
            return self.path_for(user_id).read_bytes().decode("utf-8")
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        # TODO CP1: write markdown to disk and return the file path.
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi UTF-8 trực tiếp để nội dung và số byte nhất quán trên Windows/Linux.
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        # TODO CP1: replace one occurrence inside User.md and return whether it changed.
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        # TODO CP1: return the current file size in bytes.
        try:
            return self.path_for(user_id).stat().st_size
        except FileNotFoundError:
            return 0

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return
        original = self.read_text(user_id)
        remaining = updates.copy()
        lines = []
        # Thay giá trị theo khóa và giữ lại các dòng ghi chú khác trong hồ sơ.
        for line in original.splitlines():
            key, _, _ = line.removeprefix("- ").partition(": ")
            if key in remaining:
                lines.append(f"- {key}: {remaining.pop(key)}")
            elif key not in updates:
                lines.append(line)
        lines.extend(f"- {key}: {value}" for key, value in remaining.items())
        updated = "\n".join(lines) + "\n"
        if updated != original:
            self.write_text(user_id, updated)

    def effective_profile(self, user_id: str, cutoff: int | None) -> tuple[str, set[str]]:
        lines = self.read_text(user_id).splitlines(keepends=True)
        expires: set[str] = set()
        visible: list[tuple[str, str]] = []
        for line in lines:
            key, _, value = line.removeprefix("- ").partition(": ")
            if not key.startswith(_OBSERVED_PREFIX):
                visible.append((key, line))
                continue
            field_name = key.removeprefix(_OBSERVED_PREFIX)
            if cutoff is not None and field_name in DECAY_FIELDS:
                try:
                    if int(value) <= cutoff:
                        expires.add(field_name)
                except ValueError:
                    # Hồ sơ cũ hoặc chỉnh tay có thể thiếu thời điểm hợp lệ.
                    continue
        return "".join(line for key, line in visible if key not in expires), expires


def read_fact_lines(text: str) -> dict[str, str]:
    facts = {}
    for line in text.splitlines():
        key, separator, value = line.removeprefix("- ").partition(": ")
        if separator and key in PROFILE_FIELDS and value.strip():
            facts[key] = value.strip()
    return facts


def _profile_sentences(message: str) -> list[str]:
    sentences: list[str] = []
    for sentence in split_sentences(message):
        joke = _JOKE_RETRACTION.search(sentence)
        if joke:
            if joke.start() == 0:
                # Lời báo đùa rút lại câu ngay trước nó trong cùng tin nhắn.
                del sentences[-1:]
            continue
        # Lời tự khai sau dấu đính chính thay cho mệnh đề vừa bị rút lại.
        clauses = _SELF_CORRECTION.split(sentence)
        corrected = clauses[-1]
        if len(clauses) > 1 and re.match(_SELF_PREDICATE, corrected, re.IGNORECASE):
            # Vế đính chính có thể lược chủ ngữ đã xuất hiện ở vế đầu.
            subject = re.search(rf"\b({_PERSON})\s+{_SELF_PREDICATE}", clauses[0], re.IGNORECASE)
            if subject:
                corrected = f"{subject[1]} {corrected}"
        sentences.append(corrected)
    return sentences


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    facts: dict[str, str] = {}
    for sentence in _profile_sentences(message):
        if _QUESTION.search(sentence):
            continue
        noise = _NOISE.search(sentence)
        if noise:
            # Sau dấu ngắt, lời đính chính là một mệnh đề riêng với phần gây nhiễu.
            clauses = re.split(r"[,;]", sentence[noise.end():], maxsplit=1)
            if len(clauses) == 1:
                continue
            sentence = clauses[1]
        temporary_visit = _VISIT_TIME.search(sentence) and _VISIT_PURPOSE.search(sentence)
        for key, pattern in _FACT_PATTERNS.items():
            if key == "location" and temporary_visit:
                continue
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match:
                value = match[1].rstrip(".! ").strip()
                if key in {"name", "location", "profession"}:
                    value = _CLAUSE_END.split(value, maxsplit=1)[0].strip()
                if value and len(value) <= 160:
                    facts[key] = value
    return facts


def confident_profile_updates(message: str, threshold: float) -> dict[str, str]:
    updates: dict[str, str] = {}
    for sentence in _profile_sentences(message):
        uncertain = _UNCERTAIN.search(sentence)
        # Đây là điểm theo quy tắc nhận diện lời dè dặt, không phải xác suất từ model.
        confidence = 0.45 if uncertain else 0.95
        if confidence >= threshold:
            candidate = _UNCERTAIN.sub("", sentence) if uncertain else sentence
            updates.update(extract_profile_updates(candidate))
    return updates


def profile_updates_with_timestamp(updates: dict[str, str], observed_at: int) -> dict[str, str]:
    timestamps = {
        f"{_OBSERVED_PREFIX}{key}": str(observed_at)
        for key in updates
        if key in DECAY_FIELDS
    }
    return {**updates, **timestamps}


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """TODO CP1: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    return _merge_summary("", messages, max_items)


def _merge_summary(previous: str, messages: list[dict[str, str]], max_items: int = 6) -> str:
    facts = read_fact_lines(previous)
    notes: list[str] = []
    for line in previous.splitlines():
        key, _, value = line.partition(": ")
        if key == "Ghi chú":
            notes.append(value)

    for message in messages:
        if message["role"] != "user":
            continue
        content = message["content"]
        updates = extract_profile_updates(content)
        facts.update(updates)
        sentences = split_sentences(content)
        if not updates and sentences:
            first = sentences[0]
            # Ghi lại câu đã hỏi dưới dạng ghi chú, tách khỏi các dòng fact.
            note = first
            if _QUESTION.search(first):
                note = f"Đã hỏi: {first}"
                notes = [item for item in notes if not item.startswith("Đã hỏi: ")]
            note = note[:100].rstrip()
            if note not in notes:
                notes.append(note)

    # Giữ fact qua nhiều lần nén và giới hạn số ghi chú văn bản tự do.
    limit = max(0, max_items)
    recent_notes = notes[-limit:] if limit else []
    return "\n".join([
        *(f"{key}: {value}" for key, value in facts.items()),
        *(f"Ghi chú: {note}" for note in recent_notes),
    ])


class _ThreadState(TypedDict):
    messages: list[dict[str, str]]
    summary: str
    compactions: int


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, _ThreadState] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        # TODO CP1:
        # 1. create thread state if missing
        # 2. append the new message
        # 3. trigger compaction if needed
        thread = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = thread["messages"]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return

        context_tokens = estimate_tokens(thread["summary"]) + sum(
            estimate_tokens(message["content"]) for message in messages
        )
        if context_tokens <= self.threshold_tokens:
            return

        split_at = len(messages) - keep
        thread["summary"] = _merge_summary(thread["summary"], messages[:split_at])
        del messages[:split_at]
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        # TODO CP1: return per-thread state with keys like messages, summary, compactions.
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [message.copy() for message in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        # TODO CP1: return number of compactions for this thread.
        thread = self.state.get(thread_id)
        return thread["compactions"] if thread is not None else 0
