import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core import config
from app.main import app
from app.services import chat_nlu, chat_v2, llm_client


CHAT = "/api/v1/ai/chat"
QUESTION = "Tìm laptop dưới 20 triệu, RAM từ 16GB để học lập trình"
MODEL_REPLY = "Mẫu này phù hợp với nhu cầu học lập trình của bạn."


def ollama_reply(text):
    return httpx.Response(200, json={"message": {"content": text}, "done": True, "done_reason": "stop"})


def stream_events(response):
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == {"type": "done"}
    return events[0] | {"reply": "".join(event.get("content", "") for event in events)}


@pytest.fixture
def connect_ollama(monkeypatch):
    monkeypatch.setattr(chat_nlu, "llm_client", llm_client)
    monkeypatch.setattr(chat_v2, "llm_client", llm_client)
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", "http://ollama.test:11434")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen3.5:4b")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "legacy-key")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "legacy-key")
    clients = []

    def connect(handler):
        requests = []

        def transport(request):
            assert str(request.url) == "http://ollama.test:11434/api/chat"
            assert "authorization" not in request.headers and "x-goog-api-key" not in request.headers
            payload = json.loads(request.content)
            assert payload["model"] == "qwen3.5:4b"
            assert payload["think"] is False and payload["stream"] is False
            requests.append(payload)
            return handler(request, payload)

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        clients.append(http_client)
        monkeypatch.setattr(app.state, "http_client", http_client, raising=False)
        return requests

    yield connect
    for client in clients:
        asyncio.run(client.aclose())


@pytest.mark.parametrize("path", [CHAT, CHAT + "/stream"])
def test_vietnamese_chat_uses_ollama_and_follows_up_with_catalog_price(connect_ollama, path):
    def respond(_request, payload):
        if "format" in payload:
            budget = payload["format"]["properties"]["budget_max"]
            assert budget == {"type": ["integer", "null"]}
            assert payload["options"]["num_predict"] == 400
            user_turn = json.loads(payload["messages"][1]["content"])
            assert user_turn["message"] == QUESTION
            return ollama_reply('{"intent":"recommend","usage":"lập trình"}')
        assert "Laptop Test 16GB" in payload["messages"][0]["content"]
        return ollama_reply(MODEL_REPLY)

    requests = connect_ollama(respond)
    client = TestClient(app)
    first = client.post(path, json={"message": QUESTION, "user_id": 37})
    assert first.status_code == 200
    data = first.json() if path == CHAT else stream_events(first)
    assert MODEL_REPLY in data["reply"]
    assert [product["product_id"] for product in data["recommended_products"]] == [1]
    assert "≤ 20tr" in data["conditions"]
    assert "RAM ≥ 16GB" in data["conditions"]

    follow_up = client.post(CHAT + "/stream", json={
        "message": "Cái thứ 1 giá bao nhiêu?", "conversation_id": data["conversation_id"], "user_id": 37,
    })
    assert follow_up.status_code == 200
    follow_up_data = stream_events(follow_up)
    assert follow_up_data["intent"] == "product_question"
    assert follow_up_data["conversation_id"] == data["conversation_id"]
    assert "15.000.000" in follow_up_data["reply"]
    assert len(requests) == 2


@pytest.mark.parametrize("failure", [
    "unreachable", "timeout", "invalid_json", "model_unavailable", "answer_timeout", "truncated_reply",
])
def test_vietnamese_chat_uses_template_on_ollama_failure(connect_ollama, monkeypatch, failure):
    def respond(request, payload):
        if failure == "unreachable":
            raise httpx.ConnectError("Ollama is down", request=request)
        if failure == "timeout":
            raise httpx.ReadTimeout("Ollama timed out", request=request)
        if failure == "model_unavailable":
            return httpx.Response(404, json={"error": "model not found"})
        if failure == "invalid_json":
            return ollama_reply("invalid structured reply")
        if "format" in payload:
            return ollama_reply('{"intent":"recommend"}')
        if failure == "answer_timeout":
            raise httpx.ReadTimeout("Ollama timed out while writing the answer", request=request)
        return httpx.Response(200, json={
            "message": {"content": MODEL_REPLY}, "done": True, "done_reason": "length",
        })

    requests = connect_ollama(respond)
    client = TestClient(app)
    response = client.post(CHAT, json={"message": QUESTION})
    monkeypatch.setattr(config, "LLM_PROVIDER", "none")
    template = client.post(CHAT, json={"message": QUESTION})
    assert response.status_code == template.status_code == 200
    assert response.json()["reply"] == template.json()["reply"]
    assert MODEL_REPLY not in response.json()["reply"]
    assert [product["product_id"] for product in response.json()["recommended_products"]] == [1]
    assert len(requests) == (2 if failure in {"answer_timeout", "truncated_reply"} else 1)


def test_gemini_reads_product_image_with_inline_data_and_clean_schema(monkeypatch):
    from app.services import chat_image

    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-2.5-flash")
    captured = []

    def transport(request):
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        )
        assert request.headers["x-goog-api-key"] == "test-gemini-key"
        payload = json.loads(request.content)
        captured.append(payload)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '{"device":"laptop","logo":"Apple","text":"MacBook Air M3","os":"macOS"}'}
                            ]
                        }
                    }
                ]
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http_client:
            return await chat_image.read_device_label("ZmFrZS1qcGVn", http_client)

    label = asyncio.run(run())
    assert label is not None
    assert label.device == "laptop"
    assert label.logo == "Apple"
    assert label.text == "MacBook Air M3"
    assert len(captured) == 1

    parts = captured[0]["contents"][0]["parts"]
    assert parts[1] == {"inlineData": {"mimeType": "image/jpeg", "data": "ZmFrZS1qcGVn"}}
    schema = captured[0]["generationConfig"]["responseSchema"]
    assert "title" not in schema
    assert schema["properties"]["device"]["enum"] == ["unknown", *chat_image.CATEGORY_NAMES]
    assert "maxLength" not in schema["properties"]["logo"]
    assert "maxLength" not in schema["properties"]["text"]


@pytest.mark.parametrize(("provider", "unknown"), [("gemini", "unknown"), ("ollama", "")])
def test_logo_only_image_preserves_unknown_device(monkeypatch, provider, unknown):
    from app.services import chat_image

    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", "http://ollama.test:11434")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen3.5:4b")

    def transport(request):
        payload = json.loads(request.content)
        reply = json.dumps({"device": unknown, "logo": "ASUS", "text": "", "os": ""})
        if provider == "ollama":
            assert payload["format"]["properties"]["device"]["enum"] == ["", *chat_image.CATEGORY_NAMES]
            assert payload["messages"][-1]["images"] == ["ZmFrZS1qcGVn"]
            return ollama_reply(reply)
        schema = payload["generationConfig"]["responseSchema"]
        assert "" not in schema["properties"]["device"]["enum"]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": reply}]}}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            return await chat_image.read_device_label("ZmFrZS1qcGVn", client)

    label = asyncio.run(run())
    assert label is not None
    assert label.device == "" and label.logo == "ASUS"


def test_openrouter_skips_image_json_requests(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openrouter")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-openrouter-key")
    result = asyncio.run(llm_client.generate_json("sys", "usr", image_base64="ZmFrZS1qcGVn"))
    assert result is None


@pytest.fixture
def gemini_retry(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(config, "LLM_REQUEST_TIMEOUT_SECONDS", 8.0)
    sleep = AsyncMock()
    monkeypatch.setattr(llm_client.asyncio, "sleep", sleep)
    monkeypatch.setattr(llm_client.random, "uniform", lambda a, b: 0.0)
    return sleep


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [0, 1, 2, 3])
async def test_gemini_image_retries_then_returns_label_or_fallback(gemini_retry, failures):
    from app.services import chat_image

    requests = []

    def respond(request):
        requests.append(request.content)
        if len(requests) <= failures:
            return httpx.Response(503)
        text = json.dumps({"device": "phone", "logo": "Apple", "text": "", "os": ""})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        label = await chat_image.read_device_label("ZmFrZS1qcGVn", client)
    assert len(requests) == min(failures + 1, 3)
    assert len(set(requests)) == 1
    assert [call.args[0] for call in gemini_retry.await_args_list] == [1.0, 2.0][:failures]
    if failures == 3:
        assert label is None
    else:
        assert label.device == "phone" and label.logo == "Apple"


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "status"), [
    ("ollama", 503), ("openrouter", 503), ("gemini", 400), ("gemini", 429), ("gemini", 500),
])
async def test_only_gemini_503_retries(monkeypatch, gemini_retry, provider, status):
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-openrouter-key")
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await llm_client.generate("sys", "usr", http_client=client)
    assert len(requests) == 1
    gemini_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_gemini_respects_retry_after_and_skips_delay_over_budget(gemini_retry):
    delays = iter(["3", "60"])

    def respond(request):
        return httpx.Response(503, headers={"Retry-After": next(delays)})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await llm_client.generate("sys", "usr", http_client=client)
    assert exc.value.response.headers["Retry-After"] == "60"
    gemini_retry.assert_awaited_once_with(3.0)


@pytest.mark.asyncio
async def test_gemini_request_deadline_stops_slow_retry(monkeypatch, gemini_retry):
    monkeypatch.setattr(config, "LLM_REQUEST_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(llm_client, "_GEMINI_RETRY_DELAYS", (0.0, 0.0))
    requests = []

    async def respond(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(503)
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(httpx.ReadTimeout):
            await asyncio.wait_for(llm_client.generate("sys", "usr", http_client=client), timeout=1)
    assert len(requests) == 2


@pytest.mark.asyncio
async def test_gemini_retries_before_stream_starts_only(gemini_retry):
    responses = []

    def respond(request):
        if not responses:
            response = httpx.Response(503, headers={"Retry-After": "invalid"}, stream=httpx.ByteStream(b"busy"))
        else:
            assert responses[0].is_closed
            event = json.dumps({"candidates": [{"content": {"parts": [{"text": "Xin chào"}]}}]})
            response = httpx.Response(200, text=f"data: {event}\n\ndata: [DONE]\n\n")
        responses.append(response)
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        chunks = [chunk async for chunk in llm_client.stream_text("sys", "usr", http_client=client)]
    assert chunks == ["Xin chào"]
    assert len(responses) == 2 and all(response.is_closed for response in responses)
    gemini_retry.assert_awaited_once_with(1.0)


@pytest.mark.asyncio
async def test_gemini_never_replays_partial_stream(gemini_retry):
    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}\n\n'
            raise httpx.ReadError("connection dropped")

    def respond(request):
        return httpx.Response(200, stream=BrokenStream())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        stream = llm_client.stream_text("sys", "usr", http_client=client)
        assert await anext(stream) == "Hello"
        with pytest.raises(httpx.ReadError):
            await anext(stream)
    gemini_retry.assert_not_awaited()
