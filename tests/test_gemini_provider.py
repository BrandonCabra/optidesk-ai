from unittest.mock import MagicMock, patch

import pytest

from src.gemini_provider import GeminiProviderError, generate_text


def test_generate_text_success() -> None:
    mock_client = MagicMock()
    mock_interaction = MagicMock()
    mock_interaction.output_text = "Diagnóstico generado correctamente."

    mock_client.interactions.create.return_value = mock_interaction

    with patch(
        "src.gemini_provider.genai.Client",
        return_value=mock_client,
    ) as client_factory:
        result = generate_text(
            api_key="test-api-key",
            model_id="gemini-3.5-flash-lite",
            system_prompt="Eres un analista de TI.",
            user_message="Analiza los indicadores.",
        )

    assert result == "Diagnóstico generado correctamente."
    client_factory.assert_called_once_with(api_key="test-api-key")

    request = mock_client.interactions.create.call_args.kwargs

    assert request["model"] == "gemini-3.5-flash-lite"
    assert request["input"] == "Analiza los indicadores."
    assert request["system_instruction"] == "Eres un analista de TI."
    assert request["generation_config"]["temperature"] == 0.3
    assert request["generation_config"]["max_output_tokens"] == 1024
    assert request["store"] is False

    mock_client.close.assert_called_once()


def test_generate_text_rejects_missing_api_key() -> None:
    with (
        patch("src.gemini_provider.genai.Client") as client_factory,
        pytest.raises(GeminiProviderError, match="not configured"),
    ):
        generate_text(
            api_key="",
            model_id="gemini-3.5-flash-lite",
            system_prompt="System",
            user_message="Message",
        )

    client_factory.assert_not_called()


def test_generate_text_handles_empty_response() -> None:
    mock_client = MagicMock()
    mock_interaction = MagicMock()
    mock_interaction.output_text = ""

    mock_client.interactions.create.return_value = mock_interaction

    with (
        patch(
            "src.gemini_provider.genai.Client",
            return_value=mock_client,
        ),
        pytest.raises(
            GeminiProviderError,
            match="empty or invalid response",
        ),
    ):
        generate_text(
            api_key="test-api-key",
            model_id="gemini-3.5-flash-lite",
            system_prompt="System",
            user_message="Message",
        )

    mock_client.close.assert_called_once()


def test_generate_text_sanitizes_provider_errors() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = RuntimeError(
        "Sensitive request information"
    )

    with (
        patch(
            "src.gemini_provider.genai.Client",
            return_value=mock_client,
        ),
        pytest.raises(
            GeminiProviderError,
            match="RuntimeError",
        ) as error,
    ):
        generate_text(
            api_key="test-api-key",
            model_id="gemini-3.5-flash-lite",
            system_prompt="System",
            user_message="Message",
        )

    assert "Sensitive request information" not in str(error.value)
    mock_client.close.assert_called_once()


def test_generate_text_rejects_invalid_token_limit() -> None:
    with (
        patch("src.gemini_provider.genai.Client") as client_factory,
        pytest.raises(GeminiProviderError, match="max_output_tokens"),
    ):
        generate_text(
            api_key="test-api-key",
            model_id="gemini-3.5-flash-lite",
            system_prompt="System",
            user_message="Message",
            max_output_tokens=0,
        )

    client_factory.assert_not_called()
