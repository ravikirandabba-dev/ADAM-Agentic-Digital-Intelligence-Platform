import pytest
from adam.models import get_model_adapter, UnconfiguredModelAdapter, GeminiModelAdapter, OpenAIModelAdapter


def test_default_unconfigured_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "none")

    adapter = get_model_adapter()
    assert isinstance(adapter, UnconfiguredModelAdapter)
    assert adapter.is_configured() is False


@pytest.mark.asyncio
async def test_unconfigured_model_does_not_mock_conversation():
    adapter = UnconfiguredModelAdapter()
    tokens = []
    async for token in adapter.stream_response([{"role": "user", "content": "Hello"}], ""):
        tokens.append(token)

    full_text = "".join(tokens)
    # Must NOT pretend to have answered the conversation
    assert "No conversation model API key is configured" in full_text
    assert "GEMINI_API_KEY" in full_text
    assert "Alexander Kensington" in full_text


def test_gemini_adapter_selection(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    adapter = get_model_adapter()
    assert isinstance(adapter, GeminiModelAdapter)
    assert adapter.is_configured() is True
