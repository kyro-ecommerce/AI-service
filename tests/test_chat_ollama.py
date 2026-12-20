import asyncio
import base64
import json
from io import BytesIO
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core import config, security
from app.main import app
from app.services import chat_image, chat_nlu, chat_v2, llm_client


CHAT = "/api/v1/ai/chat"
QUESTION = "Tìm laptop dưới 20 triệu, RAM từ 16GB để học lập trình"
MODEL_REPLY = "Bạn thử xem [Laptop Test 16GB](/product/1)."


def ollama_reply(text):
    return httpx.Response(200, json={"message": {"content": text}, "done": True, "done_reason": "stop"})


def stream_events(response):
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == {"type": "done"}
    return events[0] | {"reply": "".join(event.get("content", "") for event in events)}


@pytest.mark.parametrize(("case", "outcome", "reason", "public_reason"), [
    ("ok", "model", "verified", None),
    ("partial", "model", "timeout", None),
    ("reset", "direct", "business_rule", None),
    ("empty", "fallback", "empty_response", "empty_response"),
    ("timeout", "fallback", "timeout", "timeout"),
    ("quota", "fallback", "http_429", "rate_limited"),
    ("busy", "fallback", "http_503", "unavailable"),
    ("filtered", "fallback", "filtered", "filtered"),
])
def test_answer_outcome_is_per_turn_and_redacted(monkeypatch, caplog, case, outcome, reason, public_reason):
    caplog.set_level("INFO", logger="uvicorn.error.chat")
    monkeypatch.setattr(chat_v2, "llm_client", llm_client)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "private-api-key")

    async def stream(*args, **kwargs):
        if case in ("ok", "partial"):
            yield MODEL_REPLY + " "
        if case in ("partial", "timeout"):
            raise httpx.ReadTimeout("private error")
        if case in ("quota", "busy"):
            response = httpx.Response(429 if case == "quota" else 503,
                                      request=httpx.Request("GET", "https://example.test/private-url"))
            response.raise_for_status()
        if case == "filtered":
            yield "private content. Mình gợi ý [Laptop Test 16GB](/product/999). "
            yield "Bạn ưu tiên điều gì khi chọn máy?"

    monkeypatch.setattr(llm_client, "stream_text", stream)
    with TestClient(app) as client:
        response = client.post(CHAT + "/stream", headers={"X-Chat-Outcome": "1"},
                               json={"message": "Bắt đầu lại." if case == "reset" else QUESTION})
    frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    receipt = frames[-1]["answer"]
    assert receipt["outcome"] == outcome and receipt.get("reason") == public_reason
    entries = [r.message for r in caplog.records if r.message.startswith("chat_answer ")]
    assert len(entries) == 1 and receipt["turn_id"] in entries[0]
    assert f"outcome={outcome} reason={reason}" in entries[0]
    if case == "filtered":
        assert receipt["rejected"] == "missing_link,product_reference,question"
        assert "unknown_product_link:1" in entries[0]
    assert "private" not in caplog.text + response.text
    assert QUESTION not in entries[0]
    assert ("15.000.000 VNĐ" in response.text) == (outcome == "fallback")


@pytest.fixture
def connect_ollama(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_GEMINI_FALLBACK", False)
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


@pytest.mark.parametrize("provider", ["ollama", "gemini", "failover"])
@pytest.mark.parametrize("path", [CHAT, CHAT + "/stream"])
def test_only_verified_prose_survives_each_provider(monkeypatch, connect_ollama, provider, path):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini" if provider == "gemini" else "ollama")
    monkeypatch.setattr(config, "OLLAMA_GEMINI_FALLBACK", True)
    temperatures = []
    unsafe = "Máy này bảo hành 24 tháng. Máy sử dụng chip Intel Core i9. "
    answer = unsafe + MODEL_REPLY + " Bạn ưu tiên điều gì khi chọn máy? Có sẵn hàng và giao ngay."

    def respond(request):
        payload = json.loads(request.content)
        if request.url.host == "ollama.test":
            if "format" in payload:
                return ollama_reply('{"intent":"recommend"}')
            temperatures.append(("ollama", payload["options"]["temperature"]))
            return httpx.Response(503) if provider == "failover" else ollama_reply(answer)

        def gemini(text):
            return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

        if "responseSchema" in payload["generationConfig"]:
            return httpx.Response(200, json=gemini('{"intent":"recommend"}'))
        temperatures.append(("gemini", payload["generationConfig"]["temperature"]))
        if "streamGenerateContent" in request.url.path:
            frames = [f"data: {json.dumps(gemini(s))}\n\n" for s in (answer[:15], answer[15:])]
            return httpx.Response(200, text="".join(frames))
        return httpx.Response(200, json=gemini(answer))

    mock = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(app.state, "http_client", mock, raising=False)
    response = TestClient(app).post(path, json={"message": QUESTION})
    data = response.json() if path == CHAT else stream_events(response)
    expected = ["ollama", "gemini"] if provider == "failover" else [provider]
    assert temperatures == [(name, 0.1) for name in expected]
    intro, summary = data["reply"].split("Thông số theo catalog")
    assert intro.strip() == MODEL_REPLY
    assert summary.strip() == "- [Laptop Test 16GB](/product/1) · RAM 16GB"


@pytest.mark.parametrize("path", [CHAT, CHAT + "/stream"])
def test_gemini_primary_never_calls_ollama_on_failure(monkeypatch, connect_ollama, path):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "OLLAMA_GEMINI_FALLBACK", True)
    hosts = []

    def respond(request):
        hosts.append(request.url.host)
        if "responseSchema" in json.loads(request.content)["generationConfig"]:
            return httpx.Response(200, json={"candidates": [
                {"content": {"parts": [{"text": '{"intent":"recommend"}'}]}},
            ]})
        raise httpx.ReadTimeout("Gemini timed out", request=request)

    mock = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(app.state, "http_client", mock, raising=False)
    response = TestClient(app).post(path, json={"message": QUESTION})
    data = response.json() if path == CHAT else stream_events(response)
    assert hosts == ["generativelanguage.googleapis.com"] * 2
    assert "1 mẫu laptop" in data["reply"] and "15.000.000 VNĐ" in data["reply"]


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


@pytest.mark.parametrize("path", [CHAT, CHAT + "/stream"])
@pytest.mark.parametrize("failure", ["overload", "timeout", "answer_timeout", "both_fail"])
def test_local_chat_fails_over_for_this_turn_only(monkeypatch, connect_ollama, caplog, path, failure):
    caplog.set_level("INFO", logger="uvicorn.error.chat")
    monkeypatch.setattr(config, "OLLAMA_GEMINI_FALLBACK", True)
    calls = []
    recovered = False

    def respond(request):
        payload = json.loads(request.content)
        if request.url.host == "ollama.test":
            calls.append("ollama")
            assert "x-goog-api-key" not in request.headers
            if recovered or (failure == "answer_timeout" and "format" in payload):
                return ollama_reply('{"intent":"recommend"}' if "format" in payload else MODEL_REPLY)
            if failure in {"timeout", "answer_timeout"}:
                raise httpx.ReadTimeout("busy")
            return httpx.Response(503)
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.headers["x-goog-api-key"] == "legacy-key"
        calls.append("gemini")
        if failure == "both_fail":
            return httpx.Response(429)
        text = '{"intent":"recommend"}' if "responseSchema" in payload["generationConfig"] else MODEL_REPLY
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    mock = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(app.state, "http_client", mock, raising=False)
    client = TestClient(app)
    response = client.post(path, json={"message": QUESTION})
    data = response.json() if path == CHAT else stream_events(response)
    assert response.status_code == 200
    if failure == "both_fail":
        assert "outcome=fallback reason=interpretation_failed provider=gemini nlu_error=http_429" in caplog.text
        assert calls == ["ollama", "gemini"]
        assert "1 mẫu laptop" in data["reply"] and MODEL_REPLY not in data["reply"]
    else:
        assert "outcome=model reason=verified provider=gemini" in caplog.text
        assert MODEL_REPLY in data["reply"]
        assert calls == ["ollama", "ollama" if failure == "answer_timeout" else "gemini", "gemini"]
    recovered = True
    caplog.clear()
    calls.clear()
    client.post(path, json={"message": QUESTION})
    assert calls == ["ollama", "ollama"]
    assert "provider=ollama nlu_error=none switch_reason=none" in caplog.text


@pytest.mark.parametrize("path", [CHAT, CHAT + "/stream"])
@pytest.mark.parametrize("size,expected", [
    ((1280, 719), (1280, 719)),
    ((2000, 1500), (1280, 960)),
    ((1200, 1800), (853, 1280)),
    ((480, 320), (480, 320)),
])
def test_gemini_photo_keeps_aspect_and_does_not_retry_empty_brand(
    monkeypatch, connect_ollama, path, size, expected,
):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    sent = []

    def respond(request):
        payload = json.loads(request.content)
        encoded = payload["contents"][0]["parts"][1]["inlineData"]["data"]
        with Image.open(BytesIO(base64.b64decode(encoded))) as photo:
            sent.append((request.url.host, photo.size))
        text = json.dumps({"device": "laptop", "logo": "", "text": "", "os": ""})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    mock = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(app.state, "http_client", mock, raising=False)
    photo = chat_image.encode_jpeg(Image.new("RGB", size, "gray"))
    response = TestClient(app).post(path, json={"message": "Máy gì?", "image_base64": photo})
    assert response.status_code == 200
    assert sent == [("generativelanguage.googleapis.com", expected)]
    data = response.json() if path == CHAT else stream_events(response)
    assert "chưa nhận ra hãng" in data["reply"]


@pytest.mark.asyncio
async def test_image_failover_uses_original_resolution_for_gemini(monkeypatch, connect_ollama):
    monkeypatch.setattr(config, "OLLAMA_GEMINI_FALLBACK", True)
    photo = chat_image.prepare_image(chat_image.encode_jpeg(Image.new("RGB", (1280, 719), "gray")))
    sent = []

    def respond(request):
        payload = json.loads(request.content)
        ollama = request.url.host == "ollama.test"
        encoded = (payload["messages"][-1]["images"][0] if ollama
                   else payload["contents"][0]["parts"][1]["inlineData"]["data"])
        with Image.open(BytesIO(base64.b64decode(encoded))) as image:
            sent.append((request.url.host, image.size))
        if ollama:
            return httpx.Response(503)
        text = json.dumps({"device": "laptop", "logo": "Apple", "text": "", "os": ""})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        label = await chat_image.read_device_label(photo, client)
    assert label.logo == "Apple"
    assert sent == [("ollama.test", (768, 768)), ("generativelanguage.googleapis.com", (1280, 719))]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["slow", "overload", "bad_request", "missing_key", "both_fail"])
async def test_image_failover_rebuilds_gemini_schema(monkeypatch, connect_ollama, failure):
    monkeypatch.setattr(config, "OLLAMA_GEMINI_FALLBACK", True)
    monkeypatch.setattr(config, "LLM_TOTAL_BUDGET_SECONDS", 0.4)
    if failure == "missing_key":
        monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    calls = []

    async def respond(request):
        calls.append(request.url.host)
        if request.url.host == "ollama.test":
            if failure == "slow":
                await asyncio.Event().wait()
            return httpx.Response(400 if failure == "bad_request" else 429)
        payload = json.loads(request.content)
        assert payload["contents"][0]["parts"][1]["inlineData"]["data"] == "ZmFrZS1qcGVn"
        schema = payload["generationConfig"]["responseSchema"]
        assert schema["properties"]["device"]["enum"][0] == "unknown"
        if failure == "both_fail":
            return httpx.Response(403)
        text = '{"device":"laptop","logo":"Apple","text":"","os":""}'
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        label = await chat_image.read_device_label("ZmFrZS1qcGVn", client)
    if failure in {"bad_request", "missing_key"}:
        assert calls == ["ollama.test"] and label is None
    else:
        assert calls == ["ollama.test", "generativelanguage.googleapis.com"]
        assert (label is None) if failure == "both_fail" else (label.logo == "Apple")


def test_gemini_reads_product_image_with_inline_data_and_clean_schema(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_GEMINI_FALLBACK", True)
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


@pytest.mark.parametrize("path", [CHAT, CHAT + "/stream"])
@pytest.mark.parametrize("status", [200, 400, 403, 429, 503])
def test_image_failure_and_unclear_photo_are_distinct(monkeypatch, gemini_retry, caplog, path, status):
    def respond(request):
        if status != 200:
            return httpx.Response(status, text="private upstream error")
        text = json.dumps({"device": "unknown", "logo": "", "text": "", "os": ""})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    mock = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(app.state, "http_client", mock, raising=False)
    photo = chat_image.encode_jpeg(Image.new("RGB", (32, 32), "gray"))
    response = TestClient(app).post(path, json={"message": "Máy gì?", "image_base64": photo})
    assert response.status_code == 200
    data = response.json() if path == CHAT else stream_events(response)
    assert data["recommended_products"] == []
    if status == 200:
        assert "chưa đọc rõ hãng" in data["reply"]
    else:
        assert "Dịch vụ nhận diện ảnh" in data["reply"]
        assert f"operation=image provider=gemini reason=http_{status}" in caplog.text
    for secret in ("test-gemini-key", "private upstream error", photo):
        assert secret not in caplog.text + response.text


@pytest.mark.asyncio
async def test_stalled_answer_uses_remaining_turn_budget(monkeypatch, caplog):
    monkeypatch.setattr(chat_v2, "llm_client", llm_client)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-gemini-key")
    closed = asyncio.Event()

    async def stalled(*args, **kwargs):
        try:
            yield "Câu chưa hoàn thành"
            await asyncio.Event().wait()
        finally:
            closed.set()

    monkeypatch.setattr(llm_client, "stream_text", stalled)
    plan = await chat_v2.prepare_turn(
        QUESTION, conversation_id=None, user_id=0, session_id="deadline", db=None,
        limit=2, http_client=None,
    )
    plan.deadline = asyncio.get_running_loop().time() + 0.05
    async with asyncio.timeout(1):
        parts = [part async for part in chat_v2.answer_chunks(plan, QUESTION, None)]
    assert parts == [plan.fallback] and closed.is_set()
    assert "operation=answer provider=gemini reason=timeout" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{"candidates": []}, {"error": "private detail"}])
async def test_missing_gemini_content_is_unavailable(gemini_retry, caplog, payload):
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=payload)
    )) as client:
        assert await chat_image.read_device_label("ZmFrZS1qcGVn", client) is None
    assert "reason=invalid_response" in caplog.text
    assert "private detail" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["gemini", "ollama"])
async def test_image_timeout_keeps_an_initial_device(monkeypatch, provider, caplog):
    monkeypatch.setattr(config, "OLLAMA_GEMINI_FALLBACK", False)
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(config, "LLM_TOTAL_BUDGET_SECONDS", 0.15)
    calls = []

    async def respond(request):
        calls.append(request)
        if provider == "ollama" and len(calls) == 1:
            return ollama_reply('{"device":"laptop","logo":"","text":"","os":""}')
        await asyncio.Event().wait()

    photo = chat_image.encode_jpeg(Image.new("RGB", (32, 32)))
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        label = await asyncio.wait_for(chat_image.read_device_label(photo, client), timeout=1)
    assert "reason=timeout" in caplog.text
    if provider == "ollama":
        assert len(calls) == 2 and label.device == "laptop"
    else:
        assert len(calls) == 1 and label is None


@pytest.mark.parametrize("status", [200, 403, 429])
def test_internal_gemini_probe_is_protected_and_redacted(monkeypatch, gemini_retry, status, caplog):
    monkeypatch.delitem(app.dependency_overrides, security.require_internal_request)
    monkeypatch.setattr(security, "INTERNAL_API_TOKEN", "probe-test-token")
    calls = []

    def respond(request):
        calls.append(request)
        assert "inlineData" in json.loads(request.content)["contents"][0]["parts"][1]
        if status != 200:
            return httpx.Response(status, text="private upstream error")
        text = '{"device":"unknown","logo":"","text":"","os":""}'
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    mock = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(app.state, "http_client", mock, raising=False)
    client = TestClient(app)
    path = "/api/v1/ai/internal/gemini/check"
    assert client.post(path).status_code == 401
    assert client.post(path, headers={"X-Internal-Token": "wrong"}).status_code == 401
    headers = {"X-Internal-Token": "probe-test-token"}
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    assert client.post(path, headers=headers).status_code == 409
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    assert client.post(path, headers=headers).status_code == 503
    assert calls == []
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-gemini-key")
    result = client.post(path, headers=headers)
    assert len(calls) == 1
    if status == 200:
        assert result.status_code == 200 and result.json()["status"] == "ok"
    else:
        assert result.status_code == 503 and result.json()["detail"] == f"http_{status}"
    for secret in ("test-gemini-key", "probe-test-token", "private upstream error"):
        assert secret not in result.text + caplog.text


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
