import httpx
import pytest

from app.modules.llm_providers import base


def test_provider_post_retries_transient_server_errors(monkeypatch: pytest.MonkeyPatch):
    attempts = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        status_code = 503 if attempts == 1 else 200
        return httpx.Response(status_code, request=request)

    monkeypatch.setattr(base.time, "sleep", lambda _seconds: None)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        response = base.post_with_retries(client, "https://provider.test/generate")

    assert response.status_code == 200
    assert attempts == 2
