import asyncio

import httpx
import pytest

from hindsight_api.engine import llm_wrapper
from hindsight_api.engine.llm_wrapper import LLMProvider


class FakeProvider:
    def __init__(self, label, outcomes):
        self.label = label
        self.outcomes = list(outcomes)
        self.calls = 0

    async def verify_connection(self):
        return None

    async def call(self, **kwargs):
        self.calls += 1
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        return f"{self.label}:default"

    async def call_with_tools(self, **kwargs):
        self.calls += 1
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        return f"{self.label}:tools-default"


def http_status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response = httpx.Response(code, request=request, text=f"status {code}")
    return httpx.HTTPStatusError(f"status {code}", request=request, response=response)


def make_provider(monkeypatch, primary_outcomes, fallback_outcomes):
    created = []

    def fake_create_llm_provider(provider, api_key, base_url, model, **kwargs):
        label = f"{provider}/{model}"
        outcomes = primary_outcomes if not created else fallback_outcomes
        fake = FakeProvider(label, outcomes)
        created.append(fake)
        return fake

    monkeypatch.setattr(llm_wrapper, "create_llm_provider", fake_create_llm_provider)
    monkeypatch.setenv(
        "HINDSIGHT_API_LLM_FALLBACKS",
        '[{"provider":"openai","model":"kimi-k2.6","base_url":"https://ollama.com/v1","api_key_env":"HINDSIGHT_API_LLM_API_KEY"}]',
    )
    monkeypatch.setenv("HINDSIGHT_API_LLM_API_KEY", "test-key")
    monkeypatch.setenv("HINDSIGHT_API_LLM_FALLBACK_COOLDOWN_SECONDS", "60")
    llm_wrapper._llm_fallback_unhealthy_until.clear()
    provider = LLMProvider(
        provider="openai",
        api_key="test-key",
        base_url="https://ollama.com/v1",
        model="deepseek-v4-pro",
    )
    return provider, created


def test_fallback_reason_only_for_retriable_errors():
    assert llm_wrapper._fallback_reason(http_status_error(429)) == "HTTP 429"
    assert llm_wrapper._fallback_reason(http_status_error(503)) == "HTTP 503"
    assert llm_wrapper._fallback_reason(httpx.TimeoutException("timeout")) == "TimeoutException"
    assert llm_wrapper._fallback_reason(http_status_error(400)) is None
    assert llm_wrapper._fallback_reason(http_status_error(401)) is None
    assert llm_wrapper._fallback_reason(http_status_error(403)) is None


def test_fallback_json_parsing_accepts_dict_and_list(monkeypatch):
    monkeypatch.setenv(
        "HINDSIGHT_API_LLM_FALLBACKS",
        '{"provider":"openai","model":"kimi-k2.6","base_url":"https://ollama.com/v1","api_key_env":"HINDSIGHT_API_LLM_API_KEY"}',
    )
    monkeypatch.setenv("HINDSIGHT_API_LLM_API_KEY", "secret")
    specs = llm_wrapper._load_llm_fallback_specs()
    assert len(specs) == 1
    assert specs[0].provider == "openai"
    assert specs[0].model == "kimi-k2.6"
    assert specs[0].api_key == "secret"


def test_call_uses_primary_when_healthy(monkeypatch):
    provider, created = make_provider(monkeypatch, ["primary-ok"], ["fallback-ok"])

    result = asyncio.run(provider.call(messages=[{"role": "user", "content": "hi"}]))

    assert result == "primary-ok"
    assert len(created) == 1
    assert created[0].calls == 1


def test_call_falls_back_after_primary_429(monkeypatch):
    provider, created = make_provider(monkeypatch, [http_status_error(429)], ["fallback-ok"])

    result = asyncio.run(provider.call(messages=[{"role": "user", "content": "hi"}], scope="retain_extract_facts"))

    assert result == "fallback-ok"
    assert len(created) == 2
    assert created[0].calls == 1
    assert created[1].calls == 1


def test_call_does_not_fallback_on_400(monkeypatch):
    provider, created = make_provider(monkeypatch, [http_status_error(400)], ["fallback-ok"])

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(provider.call(messages=[{"role": "user", "content": "hi"}], scope="retain_extract_facts"))

    assert len(created) == 1
    assert created[0].calls == 1


def test_call_skips_primary_during_cooldown(monkeypatch):
    provider, created = make_provider(monkeypatch, [http_status_error(429), "primary-second"], ["fallback-first", "fallback-second"])

    first = asyncio.run(provider.call(messages=[{"role": "user", "content": "hi"}], scope="retain_extract_facts"))
    second = asyncio.run(provider.call(messages=[{"role": "user", "content": "hi"}], scope="retain_extract_facts"))

    assert first == "fallback-first"
    assert second == "fallback-second"
    assert created[0].calls == 1
    assert created[1].calls == 2


def test_call_with_tools_uses_fallback(monkeypatch):
    provider, created = make_provider(monkeypatch, [http_status_error(503)], ["fallback-tools-ok"])

    result = asyncio.run(
        provider.call_with_tools(
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            scope="reflect_tools",
        )
    )

    assert result == "fallback-tools-ok"
    assert len(created) == 2
