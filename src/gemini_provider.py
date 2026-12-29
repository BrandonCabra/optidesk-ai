from __future__ import annotations

import logging

from google import genai

logger = logging.getLogger(__name__)


class GeminiProviderError(Exception):
    """Error controlado durante la invocación de Google Gemini."""


def generate_text(
    *,
    api_key: str,
    model_id: str,
    system_prompt: str,
    user_message: str,
    max_output_tokens: int = 1024,
) -> str:
    """
    Generate text using the Gemini Interactions API.

    Requests are stateless to avoid server-side interaction storage.
    Credentials and provider response details are never logged.
    """

    if not api_key or not api_key.strip():
        raise GeminiProviderError("GEMINI_API_KEY is not configured")

    if not 1 <= max_output_tokens <= 4096:
        raise GeminiProviderError("Invalid max_output_tokens")

    client = None

    try:
        client = genai.Client(api_key=api_key)

        interaction = client.interactions.create(
            model=model_id,
            input=user_message,
            system_instruction=system_prompt,
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": max_output_tokens,
            },
            store=False,
        )

        generated_text = interaction.output_text

        if not isinstance(generated_text, str) or not generated_text.strip():
            raise GeminiProviderError("Gemini returned an empty or invalid response")

        return generated_text.strip()

    except GeminiProviderError:
        raise

    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Gemini API request failed [%s]",
            type(exc).__name__,
        )
        raise GeminiProviderError(
            f"Gemini API request failed [{type(exc).__name__}]"
        ) from None

    finally:
        if client is not None:
            try:
                client.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Gemini client cleanup failed [%s]",
                    type(exc).__name__,
                )
