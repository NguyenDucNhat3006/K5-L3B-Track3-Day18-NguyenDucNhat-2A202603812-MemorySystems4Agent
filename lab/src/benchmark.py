from __future__ import annotations

import json
from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any
from unicodedata import normalize

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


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
    """TODO CP4: read JSON conversations from disk."""

    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _matched_facts(answer: str, expected: list[str]) -> int:
    normalized_answer = normalize("NFC", answer).casefold()
    normalized_facts = [normalize("NFC", fact).casefold() for fact in expected]
    return sum(1 for fact in normalized_facts if fact and fact in normalized_answer)


def recall_points(answer: str, expected: list[str]) -> float:
    """TODO CP4: return 0 / 0.5 / 1 depending on how many expected facts appear."""

    matches = _matched_facts(answer, expected)
    if matches == 0:
        return 0.0
    return 1.0 if matches == len(expected) else 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """TODO CP4: add a lightweight quality score for offline mode."""

    # Điểm 0–5 tỷ lệ với số fact kỳ vọng tìm thấy trong câu trả lời.
    return 5 * _matched_facts(answer, expected) / len(expected) if expected else 0.0


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """TODO CP4: evaluate one agent over many conversations.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    users = dict.fromkeys(conversation["user_id"] for conversation in conversations)
    memory_before = sum(agent.memory_file_size(user_id) for user_id in users)
    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        training_thread = f"train-{index}"
        thread_ids.append(training_thread)
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)

        for question_index, recall in enumerate(conversation["recall_questions"]):
            recall_thread = f"recall-{index}-{question_index}"
            thread_ids.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, recall["question"])["response"]
            # Chỉ phần chấm điểm đọc các fact kỳ vọng.
            expected = recall["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    memory_after = sum(agent.memory_file_size(user_id) for user_id in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids),
        recall_score=mean(recall_scores) if recall_scores else 0.0,
        response_quality=mean(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=memory_after - memory_before,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """TODO CP4: print a markdown table or tabulated output."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    values = [
        (
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            row.recall_score,
            row.response_quality,
            row.memory_growth_bytes,
            row.compactions,
        )
        for row in rows
    ]
    return tabulate(values, headers=headers, tablefmt="github", floatfmt=".2f")


def main() -> None:
    """TODO CP4: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    config = load_config(Path(__file__).resolve().parents[2])

    # TODO CP4:
    # - load both datasets from root/lab/raw-data
    # - use tempfile.TemporaryDirectory and dataclasses.replace for isolated suite state
    # - initialize baseline and advanced agents with force_offline=True
    # - run benchmarks
    # - print comparison tables
    suites = (
        ("Standard benchmark", "conversations.json"),
        ("Long-context stress benchmark", "advanced_long_context.json"),
    )
    for title, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        with TemporaryDirectory(prefix="day18-benchmark-") as suite_dir:
            rows = []
            for name, agent_type in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                agent_config = replace(config, state_dir=Path(suite_dir) / name.lower())
                agent = agent_type(agent_config, force_offline=True)
                rows.append(run_agent_benchmark(name, agent, conversations, agent_config))

        print(f"## {title}\n")
        print(format_rows(rows))
        print()


def run_live_demo() -> None:
    config = load_config()
    if not config.live_mode:
        raise SystemExit("Enable live mode with LLM_PROVIDER and its model configuration before running the demo.")

    user_id = "synthetic-demo"
    statement = "Mình tên là Lina Chen."
    question = "Mình tên gì? Chỉ trả lời tên."
    print(f"Live demo provider={config.model.provider} model={config.model.model_name}")
    with TemporaryDirectory(prefix="day18-live-demo-") as root:
        for agent_type in (BaselineAgent, AdvancedAgent):
            for mode in ("offline", "live"):
                state_dir = Path(root) / f"{agent_type.__name__}-{mode}"
                demo_config = replace(config, state_dir=state_dir)
                writer = agent_type(demo_config, force_offline=mode == "offline")
                learned = writer.reply(user_id, "learn", statement)
                reader = agent_type(demo_config, force_offline=mode == "offline")
                recalled = reader.reply(user_id, "recall", question)
                if learned["mode"] != mode or recalled["mode"] != mode:
                    raise RuntimeError(f"Unexpected reply mode for {agent_type.__name__}.")
                print(json.dumps({
                    "agent": agent_type.__name__,
                    "mode": mode,
                    "recall": recall_points(recalled["response"], ["Lina Chen"]),
                    "prompt_tokens": learned["prompt_tokens"] + recalled["prompt_tokens"],
                    "provider_prompt_tokens": [learned.get("provider_prompt_tokens"), recalled.get("provider_prompt_tokens")],
                    "response": recalled["response"],
                }, ensure_ascii=False))


if __name__ == "__main__":
    parser = ArgumentParser(description="Run Day 18 benchmarks.")
    parser.add_argument("--live-demo", action="store_true", help="Compare offline and live on a synthetic example.")
    if parser.parse_args().live_demo:
        run_live_demo()
    else:
        main()
