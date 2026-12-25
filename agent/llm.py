"""Creates the chat model named in the settings."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.config import Settings


class ConfigurationError(Exception):
    """The settings are incomplete or wrong. The message is meant for the user."""


def create_model(settings: Settings, model: str | None = None) -> BaseChatModel:
    """Create the given provider:model, or by default LLM_MODEL."""
    model = model or settings.llm_model
    provider, _, name = model.partition(":")
    keys = {
        "google_genai": ("GOOGLE_API_KEY", settings.google_api_key),
        "anthropic": ("ANTHROPIC_API_KEY", settings.anthropic_api_key),
    }
    if provider not in keys or not name:
        raise ConfigurationError(
            f"The model is set to {model!r}. Write it as provider:model, "
            f"where provider is one of: {', '.join(keys)}."
        )
    variable, key = keys[provider]
    if not key.get_secret_value():
        raise ConfigurationError(f"{variable} is not set. Add it to .env to use {name}.")
    options = {}
    if settings.llm_temperature is not None:
        options["temperature"] = settings.llm_temperature
    return init_chat_model(
        model,
        api_key=key.get_secret_value(),
        timeout=settings.llm_timeout_s,
        # One attempt each: the agent's middleware does the retrying. Gemini counts attempts,
        # Anthropic counts retries.
        max_retries=1 if provider == "google_genai" else 0,
        **options,
    )
