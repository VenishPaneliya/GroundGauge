"""The LLM provider interface."""

from typing import Protocol, TypeVar

from pydantic import BaseModel, JsonValue, ValidationError

from groundgauge.errors import ProviderError

ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMProvider(Protocol):
    """Sends one request to a large language model.

    Implementations raise ``ProviderError`` when a request fails, and ``ProviderSetupError`` when no
    request can succeed until the user changes something, such as a wrong API key.
    """

    def complete(self, *, system: str, prompt: str, schema: dict[str, JsonValue]) -> str:
        """Return the model's reply, which should be JSON matching the schema."""
        ...


def complete_as(provider: LLMProvider, reply: type[ModelT], *, system: str, prompt: str) -> ModelT:
    """Send a request and validate the reply. Invalid replies raise ``ProviderError``."""
    text = provider.complete(system=system, prompt=prompt, schema=reply.model_json_schema())
    try:
        return reply.model_validate_json(text)
    except ValidationError as error:
        raise ProviderError(
            f"the model's reply does not match the requested format: {text[:200]!r}"
        ) from error
