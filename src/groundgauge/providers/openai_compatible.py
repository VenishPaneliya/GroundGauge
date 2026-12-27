"""A provider for services that follow the OpenAI chat completions API."""

import os
import time
from importlib.util import find_spec
from typing import TYPE_CHECKING, Literal

from pydantic import JsonValue

from groundgauge.errors import MissingDependencyError, ProviderError, ProviderSetupError

if TYPE_CHECKING:
    import httpx

_OPENAI_URL = "https://api.openai.com/v1"
_RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504})
_SETUP_STATUSES = frozenset({401, 403, 404})
_LONGEST_WAIT = 30.0


class OpenAICompatibleProvider:
    """Calls a chat completions endpoint: OpenAI, or servers such as llama.cpp, vLLM and Ollama.

    **The answer and context are sent to this service.** Use a local server for private data.

    Args:
        model: The model name.
        base_url: The API address, up to and including ``/v1``.
        api_key_env: The environment variable that holds the API key. It may be unset for servers
            that need no key, but not for OpenAI.
        temperature: Use ``None`` to leave it out, as some models do not accept it.
        response_format: How to request JSON. Use ``"json_object"`` or ``None`` for servers without
            support for JSON schemas.
        timeout: Seconds to wait for each request.
        max_retries: How often to retry after connection problems, rate limits and server errors.
        client: Your own ``httpx.Client``, for example to set a proxy.

    Raises:
        MissingDependencyError: If ``httpx`` is not installed.
        ProviderSetupError: If the OpenAI API key is not set.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = _OPENAI_URL,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float | None = 0.0,
        response_format: Literal["json_schema", "json_object"] | None = "json_schema",
        timeout: float = 60.0,
        max_retries: int = 2,
        client: "httpx.Client | None" = None,
    ) -> None:
        """Create a provider. No request is sent yet."""
        if find_spec("httpx") is None:
            raise MissingDependencyError(
                "OpenAICompatibleProvider needs httpx. "
                'Install it with: pip install "groundgauge[openai]"'
            )
        import httpx

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.response_format = response_format
        self.max_retries = max_retries
        if self.base_url == _OPENAI_URL and not os.environ.get(api_key_env):
            raise ProviderSetupError(f"set the environment variable {api_key_env} to your API key")
        self._client = client or httpx.Client(timeout=timeout)

    def describe(self) -> dict[str, JsonValue]:
        """Return the settings to record with each result. The API key is never included."""
        return {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "response_format": self.response_format,
        }

    def complete(self, *, system: str, prompt: str, schema: dict[str, JsonValue]) -> str:
        """Return the model's reply."""
        body: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.response_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            }
        elif self.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}

        response = self._post(body)
        try:
            choice = response.json()["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, LookupError, TypeError) as error:
            raise ProviderError("the service returned an unexpected response") from error
        if choice.get("finish_reason") == "length":
            raise ProviderError("the reply was cut off because it reached the token limit")
        if not isinstance(content, str):
            raise ProviderError("the model returned no text, which can mean that it refused")
        return content

    def _post(self, body: dict[str, object]) -> "httpx.Response":
        import httpx

        key = os.environ.get(self.api_key_env)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        attempt = 0
        while True:
            retry_after = None
            try:
                response = self._client.post(
                    f"{self.base_url}/chat/completions", json=body, headers=headers
                )
            except httpx.TransportError as error:
                problem = f"could not reach {self.base_url}: {type(error).__name__}"
                if attempt >= self.max_retries:
                    raise ProviderError(problem) from error
            else:
                if response.is_success:
                    return response
                problem = f"the service returned status {response.status_code}"
                detail = " ".join(response.text.split())[:200]
                if detail:
                    problem += f": {detail}"
                if response.status_code in _SETUP_STATUSES:
                    raise ProviderSetupError(problem)
                if response.status_code not in _RETRY_STATUSES or attempt >= self.max_retries:
                    raise ProviderError(problem)
                retry_after = response.headers.get("retry-after")
            time.sleep(_wait(attempt, retry_after))
            attempt += 1


def _wait(attempt: int, retry_after: str | None) -> float:
    try:
        seconds = float(retry_after) if retry_after else 0.5 * 2**attempt
    except ValueError:  # The header may hold a date instead of a number of seconds.
        seconds = 0.5 * 2**attempt
    return min(max(seconds, 0.0), _LONGEST_WAIT)
