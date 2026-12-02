"""v0.2: EVALUATE_MODEL swaps only the evidence judge (used for the distilled 1.5B judge)."""

import json

from app.config import Settings
from app.llm import OpenAICompatibleLLM, build_messages
from app.prompts import EVALUATE_SYSTEM
from app.schemas import EvidenceVerdict
from tests.conftest import ScriptedLLM
from tests.test_agent import cited_answer, make_agent, plan, verdict


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, llm_api_key="k", llm_model="answer-model", **kw)


def test_model_for_roles():
    s = _settings(llm_fast_model="cheap", evaluate_model="judge")
    assert s.model_for("evaluate", fast=True) == "judge"
    assert s.model_for("plan", fast=True) == "cheap"
    assert s.model_for("refine", fast=True) == "cheap"
    assert s.model_for("answer") == "answer-model"


def test_evaluate_model_defaults_to_fast_model():
    assert _settings(llm_fast_model="cheap").model_for("evaluate", fast=True) == "cheap"
    assert _settings().model_for("evaluate", fast=True) == "answer-model"


def test_agent_tags_every_call_with_its_role(indexed, retriever, store, settings):
    llm = ScriptedLLM({"QueryPlan": plan(), "EvidenceVerdict": verdict(False), "CitedAnswer": cited_answer})
    result = make_agent(llm, retriever, store, settings.model_copy(update={"max_rounds": 2})).run("TileAttn memory?")
    roles = [c["role"] for c in llm.calls]
    assert roles == ["plan", "evaluate", "refine", "evaluate", "answer"]
    assert [u.role for u in result.usages] == roles


class _FakeCompletions:
    def __init__(self):
        self.sent: list[dict] = []

    def create(self, **kwargs):
        self.sent.append(kwargs)
        content = json.dumps({"sufficient": True, "missing_information": [], "relevant_source_ids": ["S1"],
                              "confidence": "high"})

        class R:  # minimal OpenAI response shape
            choices = [type("C", (), {"message": type("M", (), {"content": content})()})()]
            usage = type("U", (), {"prompt_tokens": 100, "completion_tokens": 20})()

        return R()


def test_real_client_sends_evaluate_to_evaluate_model():
    s = _settings(llm_fast_model="cheap", evaluate_model="judge")
    llm = OpenAICompatibleLLM(s)
    fake = _FakeCompletions()
    llm.client = type("Client", (), {"chat": type("Chat", (), {"completions": fake})()})()
    verdict_, usage = llm.complete_json(EVALUATE_SYSTEM, "Question: q", EvidenceVerdict, fast=True, role="evaluate")
    assert fake.sent[0]["model"] == "judge" and usage.model == "judge" and usage.role == "evaluate"
    assert verdict_.sufficient is True
    llm.complete_json("plan", "q", EvidenceVerdict, fast=True, role="plan")
    assert fake.sent[1]["model"] == "cheap"
    # the messages are exactly what build_messages produces (the distilled judge is trained on these)
    assert fake.sent[0]["messages"] == build_messages(EVALUATE_SYSTEM, "Question: q", EvidenceVerdict)


def test_failed_judge_call_counts_as_insufficient_not_a_crash(indexed, retriever, store, settings):
    """A gateway 504 / timeout in evaluate must not abort a run (e.g. an overnight evaluation)."""
    from app.llm import LLMUnavailableError

    def boom(s, u):
        raise LLMUnavailableError("judge call failed: APITimeoutError")

    llm = ScriptedLLM({"QueryPlan": plan(), "EvidenceVerdict": boom, "CitedAnswer": cited_answer})
    result = make_agent(llm, retriever, store, settings.model_copy(update={"max_rounds": 2})).run("TileAttn?")
    evals = [e for e in result.trace if e["node"] == "evaluate"]
    assert len(evals) == 2 and all(e["malformed"] and e["unavailable"] for e in evals)
    assert result.answer  # still answered, with the limitation note


def test_real_client_wraps_transport_errors():
    import httpx
    import openai
    import pytest

    from app.llm import LLMOutputError, LLMUnavailableError

    s = _settings(evaluate_model="judge")
    llm = OpenAICompatibleLLM(s)

    class Failing:
        def create(self, **kw):
            raise openai.APITimeoutError(request=httpx.Request("POST", "http://gw/v1/chat/completions"))

    llm.client = type("Client", (), {"chat": type("Chat", (), {"completions": Failing()})()})()
    with pytest.raises(LLMUnavailableError) as ei:
        llm.complete_json(EVALUATE_SYSTEM, "q", EvidenceVerdict, role="evaluate")
    assert isinstance(ei.value, LLMOutputError)
