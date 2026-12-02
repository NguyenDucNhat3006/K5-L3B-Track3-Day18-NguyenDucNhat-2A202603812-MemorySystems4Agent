from dataclasses import replace
from types import SimpleNamespace

import pytest

import agent_advanced
import agent_baseline
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from memory_store import estimate_tokens


def test_confidence_threshold_changes_persistent_recall(config, monkeypatch):
    monkeypatch.setenv("PROFILE_DECAY_DAYS", "0")
    relaxed = AdvancedAgent(replace(config, state_dir=config.state_dir / "relaxed", confidence_threshold=0.4), True)
    strict = AdvancedAgent(replace(config, state_dir=config.state_dir / "strict", confidence_threshold=0.7), True)
    for agent in (relaxed, strict):
        agent.reply("an", "learn", "Mình đang sống ở Tam Kỳ.")
        assert "Tam Kỳ" in agent.reply("an", "first-recall", "Mình ở đâu?")["response"]
        agent.reply("an", "learn", "Có lẽ mình đang sống ở Quy Nhơn.")

    assert "Quy Nhơn" in relaxed.reply("an", "recall", "Mình ở đâu?")["response"]
    assert "Quy Nhơn" in relaxed.profile_store.read_text("an")
    assert "Tam Kỳ" in strict.reply("an", "recall", "Mình ở đâu?")["response"]
    assert "Quy Nhơn" not in strict.profile_store.read_text("an")


def test_decay_expires_unconfirmed_facts_and_keeps_refreshed_fields(config, monkeypatch):
    day = 86_400
    now = [1_700_000_000]
    monkeypatch.setattr(agent_advanced, "time", lambda: now[0])
    monkeypatch.setenv("PROFILE_DECAY_DAYS", "0")
    control = AdvancedAgent(replace(config, state_dir=config.state_dir / "control"), True)
    monkeypatch.setenv("PROFILE_DECAY_DAYS", "2")
    decaying = AdvancedAgent(config, True)
    statement = "Mình tên là Mai Chi. Mình sống ở Tam Kỳ. Mình làm kế toán."
    question = "Mình tên gì, ở đâu và làm nghề gì?"
    for agent in (control, decaying):
        agent.reply("mai", "learn", statement)

    now[0] += day
    assert "kế toán" in decaying.reply("mai", "before", question)["response"]
    decaying.reply("mai", "refresh", "Mình vẫn ở Tam Kỳ.")
    now[0] += day
    restarted = AdvancedAgent(config, True)
    for agent, thread in ((decaying, "learn"), (restarted, "fresh")):
        answer = agent.reply("mai", thread, question)["response"]
        assert "Mai Chi" in answer and "Tam Kỳ" in answer
        assert "kế toán" not in answer
    assert "kế toán" in control.reply("mai", "fresh", question)["response"]
    restarted.reply("mai", "refresh", "Mình vẫn làm kế toán.")
    assert "kế toán" in restarted.reply("mai", "after", question)["response"]


def test_live_routing_provider_usage_and_safe_retry(config, monkeypatch):
    monkeypatch.setenv("PROFILE_DECAY_DAYS", "0")
    configurations = []
    prompts = []

    class StubModel:
        def invoke(self, prompt):
            prompts.append(prompt)
            message = prompt[-1][1]
            if message.startswith("Mình làm"):
                raise RuntimeError("Provider unavailable")
            if message == "Xin chào":
                return SimpleNamespace(content="Chào bạn", usage_metadata=None)
            return SimpleNamespace(content="Tên là Mai Chi", usage_metadata={"input_tokens": 19})

    def build(model_config):
        configurations.append(model_config)
        return StubModel()

    monkeypatch.setattr(agent_advanced, "build_chat_model", build)
    monkeypatch.setattr(agent_baseline, "build_chat_model", build)
    live_config = replace(config, live_mode=True)
    offline = AdvancedAgent(live_config, force_offline=True)
    assert offline.reply("mai", "teach", "Mình tên là Mai Chi.")["mode"] == "offline"
    assert not configurations

    advanced = AdvancedAgent(live_config)
    baseline = BaselineAgent(live_config)
    result = advanced.reply("mai", "new", "Mình tên gì?")
    assert result["mode"] == "live" and result["prompt_tokens"] == 19
    assert "Mai Chi" in "\n".join(content for _, content in prompts[-1])
    assert advanced.prompt_token_usage("new") == 19
    result = baseline.reply("mai", "new", "Xin chào")
    assert result["mode"] == "live" and result["provider_prompt_tokens"] is None
    assert result["prompt_tokens"] == estimate_tokens("Xin chào")
    assert configurations == [live_config.model, live_config.model]

    before = advanced.profile_store.read_text("mai")
    with pytest.raises(RuntimeError, match="Provider unavailable"):
        advanced.reply("mai", "retry", "Mình làm kế toán.")
    assert advanced.profile_store.read_text("mai") == before
    assert advanced.token_usage("retry") == advanced.prompt_token_usage("retry") == 0
    advanced.reply("mai", "retry", "Mình tên gì?")
    assert all("Mình làm kế toán" not in content for _, content in prompts[-1])
