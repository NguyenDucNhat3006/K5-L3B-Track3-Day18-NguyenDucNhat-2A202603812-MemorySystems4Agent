from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from memory_store import PROFILE_FIELDS, extract_profile_updates
from model_provider import build_chat_model
from model_provider import input_tokens_from_usage, message_text
from vi_text import normalize_text


_RECALL_FIELDS = {
    "name": r"\btên\b",
    "location": r"\b(?:ở đâu|sống ở|còn ở|nơi (?:(?:mình|tôi|em) (?:đang )?)?(?:ở|sống))\b",
    "profession": r"\b(?:nghề|công việc|làm gì)\b",
    "response_style": r"\b(?:style|(?:cách|kiểu) trả lời|trả lời (?:như|thế) nào)\b",
    "interests": r"\b(?:mối quan tâm|quan tâm)\b",
    "favorite_drink": r"\b(?:đồ uống|thích uống)\b",
    "favorite_food": r"\b(?:món ăn|thích ăn)\b",
    "pet": r"\b(?:thú cưng|nuôi con gì|nuôi con nào)\b",
}


def _session_key(thread_id: str, user_id: str = "") -> str:
    # Tiền tố độ dài giúp phân biệt các cặp ID dù ID có chứa dấu phân cách.
    return f"{len(thread_id)}:{thread_id}{user_id}"


def _requested_fields(message: str) -> list[str]:
    text = normalize_text(message).casefold()
    if "?" not in text and not re.search(r"\b(?:nhắc lại|nhớ lại|tóm tắt|là gì|ở đâu|tên gì|nghề gì)\b", text):
        return []
    return [key for key, pattern in _RECALL_FIELDS.items() if re.search(pattern, text)]


def invoke_live_model(model, prompt: list[tuple[str, str]]) -> dict[str, Any]:
    result = model.invoke(prompt)
    response = message_text(result).strip()
    if not response:
        raise ValueError("Live provider returned an empty response.")
    provider_tokens = input_tokens_from_usage([result])
    prompt_tokens = provider_tokens
    if prompt_tokens is None:
        prompt_tokens = sum(estimate_tokens(content) for _, content in prompt)
    return {
        "response": response,
        "prompt_tokens": prompt_tokens,
        "provider_prompt_tokens": provider_tokens,
        "mode": "live",
    }


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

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
        if not self.force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        key = _session_key(thread_id, user_id)
        if self.langchain_agent is not None:
            return self._reply_live(key, message)
        return self._reply_offline(key, message)

    def token_usage(self, thread_id: str) -> int:
        # TODO CP2: return cumulative agent token count for one thread.
        # Bộ đếm nhận thread_id nên cộng lượt của các phiên mang cùng ID đó.
        prefix = _session_key(thread_id)
        return sum(session.token_usage for key, session in self.sessions.items() if key.startswith(prefix))

    def prompt_token_usage(self, thread_id: str) -> int:
        # TODO CP2: estimate how much prompt context this baseline kept processing.
        prefix = _session_key(thread_id)
        return sum(session.prompt_tokens_processed for key, session in self.sessions.items() if key.startswith(prefix))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Đo prompt trước khi thêm phản hồi để mỗi lượt chỉ tính câu hỏi hiện tại một lần.
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)
        requested_fields = _requested_fields(message)
        if requested_fields:
            facts: dict[str, str] = {}
            for item in session.messages:
                if item["role"] == "user":
                    facts.update(extract_profile_updates(item["content"]))
            answers = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in requested_fields if key in facts]
            response = "\n".join(answers) if answers else "Mình chưa có thông tin đó trong cuộc trò chuyện này."
        else:
            response = "Mình đã nhận tin nhắn."

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.get(thread_id) or SessionState()
        prompt = [(item["role"], item["content"]) for item in session.messages]
        prompt.append(("user", message))
        result = invoke_live_model(self.langchain_agent, prompt)
        response = result["response"]
        session.messages.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ])
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += result["prompt_tokens"]
        self.sessions[thread_id] = session
        return result

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        return build_chat_model(self.config.model)
