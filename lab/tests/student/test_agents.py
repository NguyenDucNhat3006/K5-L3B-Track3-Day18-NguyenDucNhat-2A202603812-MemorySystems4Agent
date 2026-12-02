from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from agent_baseline import _session_key
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore
from memory_store import read_fact_lines


def make_config(tmp_path: Path):
    """TODO CP5: build an isolated config for tests."""

    # Hint:
    # - point `state_dir` into tmp_path
    # - reduce compact threshold so compaction happens quickly in tests
    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "agent-state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """TODO CP5: verify `User.md` can be created, updated, and edited."""

    root = tmp_path / "profiles"
    store = UserProfileStore(root)
    assert store.read_text("mai") == ""
    path = store.write_text("mai", "Tam Kỳ, Tam Kỳ")
    store.write_text("an", "Quảng Ngãi")

    assert path.name == "User.md"
    assert store.edit_text("mai", "Tam Kỳ", "Quy Nhơn")
    assert not store.edit_text("mai", "Hà Tiên", "Hội An")
    reopened = UserProfileStore(root)
    assert reopened.read_text("mai") == "Quy Nhơn, Tam Kỳ"
    assert reopened.read_text("an") == "Quảng Ngãi"
    assert reopened.file_size("mai") == len("Quy Nhơn, Tam Kỳ".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """TODO CP5: verify long threads trigger compaction."""

    config = make_config(tmp_path)
    memory = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    thread = "learn"
    memory.append(thread, "user", "Mình tên là Hải Vân.")
    assert memory.compaction_count(thread) == 0

    turns = [f"Ghi chú {index}. " + "Mô tả hệ thống phần mềm. " * 25 for index in range(8)]
    for message in turns:
        memory.append(thread, "user", message)

    context = memory.context(thread)
    assert context["compactions"] > 1
    assert "Hải Vân" in context["summary"]
    assert context["messages"] == [{"role": "user", "content": message} for message in turns[-2:]]
    assert memory.context("other") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    """TODO CP5: verify advanced remembers across sessions and baseline does not."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    question = "Mình tên gì và hiện tại ở đâu?"
    for agent in (baseline, advanced):
        agent.reply("mai", "learn", "Mình tên là Mai Chi. Mình đang sống ở Tam Kỳ.")

    assert "Mai Chi" in baseline.reply("mai", "learn", question)["response"]
    assert "Mai Chi" not in baseline.reply("mai", "fresh", question)["response"]

    # Đính chính ở thread khác để kiểm tra ưu tiên của hồ sơ khi đọc lại.
    advanced.reply("mai", "update", "Mình không còn ở Tam Kỳ, giờ chuyển sang Quy Nhơn.")
    advanced.reply("an", "learn", "Mình tên là An. Mình đang sống ở Hội An.")
    restarted = AdvancedAgent(config, force_offline=True)
    for reply in (
        advanced.reply("mai", "learn", question)["response"],
        restarted.reply("mai", "fresh", question)["response"],
    ):
        assert "Mai Chi" in reply and "Quy Nhơn" in reply
        assert "Tam Kỳ" not in reply and "Hội An" not in reply

    profile = restarted.profile_store.read_text("mai")
    recall = restarted.reply("mai", "recall", "Nhắc lại giúp mình tên và nơi ở hiện tại.")
    assert "Mai Chi" in recall["response"] and "Quy Nhơn" in recall["response"]
    assert restarted.profile_store.read_text("mai") == profile


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """TODO CP5: compare prompt load of baseline vs advanced on a long thread."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply("mai", "long", "Mình tên là Mai Chi.")
        for index in range(24):
            message = f"Ghi chú kỹ thuật {index}. " + "Kiểm thử trên nhiều cấu hình. " * 30
            agent.reply("mai", "long", message)
        assert "Mai Chi" in agent.reply("mai", "long", "Mình tên gì?")["response"]

    assert baseline.compaction_count("long") == 0
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")


@pytest.mark.parametrize(
    "seed, noise, question, expected, forbidden",
    [
        (
            "Mình sống ở Tam Kỳ.", "Tuần này mình ở Đà Lạt để dự hội thảo.",
            "Mình ở đâu?", "Tam Kỳ", ("Đà Lạt",),
        ),
        (
            "Mình tên là Mai Chi.", "Mình tên là Cá Mập. Đùa thôi!",
            "Mình tên gì?", "Mai Chi", ("Cá Mập",),
        ),
        (
            "Mình sống ở Tam Kỳ.", "Mình sống ở Hải Phòng hay Nam Định nhỉ.",
            "Mình ở đâu?", "Tam Kỳ", ("Hải Phòng", "Nam Định"),
        ),
        (
            "Mình sống ở Tam Kỳ.", "Mình ở Đà Lạt ba ngày để họp với khách hàng.",
            "Mình ở đâu?", "Tam Kỳ", ("Đà Lạt",),
        ),
        (
            "Mình tên là Mai Chi.", "Mình tên là Cá Mập, đùa thôi!",
            "Mình tên gì?", "Mai Chi", ("Cá Mập",),
        ),
    ],
    ids=["conference-visit", "retracted-joke", "indirect-question", "explicit_duration", "inline_joke"],
)
def test_profile_ignores_noise_after_restart(tmp_path, seed, noise, question, expected, forbidden):
    config = make_config(tmp_path)
    writer = AdvancedAgent(config, force_offline=True)
    writer.reply("learner", "seed", seed)
    profile = writer.profile_store.path_for("learner")
    original = profile.read_bytes()

    writer.reply("learner", "input", noise)
    assert profile.read_bytes() == original

    reader = AdvancedAgent(config, force_offline=True)
    answer = reader.reply("learner", "recall", question)["response"]
    assert expected in answer
    assert all(value not in answer for value in forbidden)
    assert profile.read_bytes() == original


@pytest.mark.parametrize(
    "seed, correction, question, outdated, new",
    [
        (
            "Mình đang sống ở Hải Phòng.",
            "Mình đang sống ở Hải Phòng, à không, mình đang sống ở Nam Định.",
            "Mình ở đâu?", ("Hải Phòng",), "Nam Định",
        ),
        (
            "Mình đang làm kế toán.",
            "Mình đang làm kế toán, à không, mình đang làm kiểm toán.",
            "Mình làm nghề gì?", ("kế toán",), "kiểm toán",
        ),
        (
            "Mình ở Tam Kỳ.",
            "Mình ở Hải Phòng, à không, ở Nam Định.",
            "Mình ở đâu?", ("Tam Kỳ", "Hải Phòng"), "Nam Định",
        ),
    ],
    ids=["location", "profession", "elided_subject"],
)
def test_inline_correction_replaces_old_fact(tmp_path, seed, correction, question, outdated, new):
    config = make_config(tmp_path)
    writer = AdvancedAgent(config, force_offline=True)
    writer.reply("learner", "seed", seed)
    writer.reply("learner", "input", correction)

    reader = AdvancedAgent(config, force_offline=True)
    answer = reader.reply("learner", "recall", question)["response"]
    profile = reader.profile_store.read_text("learner")
    assert new in answer and new in profile
    assert all(old not in answer and old not in profile for old in outdated)


def test_question_only_thread_compacts_into_notes_without_facts(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    for index in range(1, 13):
        question = f"Mình đang sống ở đâu trong hồ sơ số {index}?"
        answer = agent.reply("learner", "questions", question)["response"]

    context = agent.compact_memory.context(_session_key("questions", "learner"))
    assert context["compactions"] > 0
    assert "Ghi chú: Đã hỏi: Mình đang sống ở đâu" in context["summary"]
    assert context["summary"].count("Ghi chú: Đã hỏi:") == 1
    assert read_fact_lines(context["summary"]) == {}
    assert context["messages"][-2:] == [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    assert not agent.profile_store.path_for("learner").exists()


def test_profession_recall_without_question_mark_does_not_write(tmp_path):
    config = make_config(tmp_path)
    writer = AdvancedAgent(config, force_offline=True)
    writer.reply("learner", "seed", "Mình làm kiểm toán.")
    profile = writer.profile_store.path_for("learner")
    original = profile.read_bytes()

    reader = AdvancedAgent(config, force_offline=True)
    answer = reader.reply("learner", "recall", "Mình hiện làm nghề gì")["response"]
    assert "kiểm toán" in answer
    assert profile.read_bytes() == original
