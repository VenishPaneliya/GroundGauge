import json
from collections.abc import Callable

import httpx
import pytest

from groundgauge import ProviderError, ProviderSetupError
from groundgauge.providers import OpenAICompatibleProvider

Handler = Callable[[httpx.Request], httpx.Response]
KEY = "test-key-value"


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr("groundgauge.providers.openai_compatible.time.sleep", recorded.append)
    return recorded


def reply(content: str | None, finish_reason: str = "stop") -> httpx.Response:
    choice = {"message": {"content": content}, "finish_reason": finish_reason}
    return httpx.Response(200, json={"choices": [choice]})


def complete(handler: Handler, **settings: object) -> str:
    provider = OpenAICompatibleProvider(
        "m",
        base_url="http://localhost:1/v1/",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        **settings,  # type: ignore[arg-type]
    )
    return provider.complete(system="s", prompt="p", schema={"type": "object"})


def test_request_has_the_expected_form(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return reply("{}")

    assert complete(handler) == "{}"
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "http://localhost:1/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert [message["content"] for message in body["messages"]] == ["s", "p"]
    assert body["temperature"] == 0
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}


def test_optional_settings_can_be_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        assert set(json.loads(request.content)) == {"model", "messages"}
        return reply("{}")

    complete(handler, temperature=None, response_format=None)


def test_temporary_problems_are_retried(waits: list[float]) -> None:
    responses = iter([httpx.Response(429, headers={"retry-after": "3"}), httpx.Response(503)])
    assert complete(lambda _: next(responses, reply("ok"))) == "ok"
    assert waits == [3.0, 1.0]


def test_retries_are_limited(waits: list[float]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderError, match="could not reach http://localhost:1/v1"):
        complete(handler)
    assert len(waits) == 2


def test_very_long_waits_are_capped(waits: list[float]) -> None:
    responses = iter([httpx.Response(429, headers={"retry-after": "9999"})])
    complete(lambda _: next(responses, reply("ok")))
    assert waits == [30.0]


@pytest.mark.parametrize("status", [401, 403, 404])
def test_setup_problems_are_not_retried(status: int, waits: list[float]) -> None:
    with pytest.raises(ProviderSetupError, match=f"status {status}: nope"):
        complete(lambda _: httpx.Response(status, text="nope"))
    assert waits == []


def test_other_client_errors_are_not_retried(waits: list[float]) -> None:
    with pytest.raises(ProviderError, match="status 400"):
        complete(lambda _: httpx.Response(400))
    assert waits == []


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(200, text="<html>"), "unexpected response"),
        (httpx.Response(200, json={"choices": []}), "unexpected response"),
        (httpx.Response(200, json=[]), "unexpected response"),
        (reply(None), "no text"),
        (reply('{"a":', "length"), "cut off"),
    ],
)
def test_unusable_responses_are_errors(response: httpx.Response, message: str) -> None:
    with pytest.raises(ProviderError, match=message):
        complete(lambda _: response)


def test_openai_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderSetupError, match="OPENAI_API_KEY"):
        OpenAICompatibleProvider("m")


def test_key_is_never_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    provider = OpenAICompatibleProvider("m")
    assert KEY not in str(provider.describe())
    assert KEY not in str(vars(provider))
