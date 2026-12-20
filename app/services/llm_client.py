"""The one LLM client used by requirement interpretation and answer writing.

Ollama is the default. The caller handles provider failure with a deterministic
reply. Hosted providers require explicit selection and credentials.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from contextlib import aclosing
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Awaitable, Callable, Literal, TypeVar

import httpx

from app.core import config

Provider = Literal["ollama", "gemini", "openrouter"]
T = TypeVar("T")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_GEMINI_RETRY_DELAYS = (1.0, 2.0)
logger = logging.getLogger("ai-service.llm")


def chat_deadline() -> float:
    """One monotonic deadline per turn, including retries and streamed answers."""
    return asyncio.get_running_loop().time() + min(30.0, config.LLM_TOTAL_BUDGET_SECONDS)


def report_failure(operation: str, exc: Exception, *, provider: Provider | None = None) -> str:
    """Only log controlled values. Exception messages can contain credentials or input."""
    if isinstance(exc, httpx.HTTPStatusError):
        reason = f"http_{exc.response.status_code}"
    elif isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        reason = "timeout"
    elif isinstance(exc, httpx.RequestError):
        reason = "connection_error"
    else:
        reason = "invalid_response"
    logger.warning(
        "LLM failure operation=%s provider=%s reason=%s error=%s",
        operation, provider or configured_provider() or "none", reason, type(exc).__name__,
    )
    return reason


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    """Respect Retry-After (seconds or HTTP date) and stagger concurrent retries."""
    delay = _GEMINI_RETRY_DELAYS[attempt] + random.uniform(0, 0.25)
    header = response.headers.get("Retry-After", "").strip()
    if not header:
        return delay
    try:
        if header.isdecimal():
            return max(delay, float(header))
        return max(delay, parsedate_to_datetime(header).timestamp() - time.time())
    except (ValueError, OverflowError, OSError):
        return delay


async def _send(
    client: httpx.AsyncClient, provider: Provider, url: str, headers: dict, payload: dict,
    *, timeout: float, stream: bool = False,
) -> httpx.Response:
    """Share one Gemini deadline across attempts. Never replay a started stream."""
    if provider != "gemini":
        request = client.build_request("POST", url, headers=headers, json=payload, timeout=timeout)
        return await client.send(request, stream=stream)

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    attempt = 0
    try:
        async with asyncio.timeout_at(deadline):
            while True:
                request = client.build_request(
                    "POST", url, headers=headers, json=payload, timeout=deadline - loop.time()
                )
                response = await client.send(request, stream=stream)
                if response.status_code != 503 or attempt == len(_GEMINI_RETRY_DELAYS):
                    return response
                delay = _retry_delay(response, attempt)
                if loop.time() + delay >= deadline:
                    return response
                logger.warning("Gemini HTTP 503 retry=%d delay=%.2fs", attempt + 1, delay)
                await response.aclose()
                await asyncio.sleep(delay)
                attempt += 1
    except TimeoutError as exc:
        raise httpx.ReadTimeout("Gemini request deadline exceeded") from exc


def configured_provider() -> Provider | None:
    if config.LLM_PROVIDER == "ollama" and config.OLLAMA_BASE_URL and config.OLLAMA_MODEL:
        return "ollama"
    if config.LLM_PROVIDER == "gemini" and config.GEMINI_API_KEY.strip():
        return "gemini"
    if config.LLM_PROVIDER == "openrouter" and config.OPENROUTER_API_KEY.strip():
        return "openrouter"
    return None


@dataclass
class ChatRoute:
    """A provider choice scoped to one turn, never shared between customers."""

    provider: Provider | None
    deadline: float
    interpretation_error: str | None = None
    switch_reason: str | None = None

    async def run(self, send: Callable[[Provider | None], Awaitable[T]]) -> T:
        if not (
            self.provider == "ollama" and config.OLLAMA_GEMINI_FALLBACK
            and config.GEMINI_API_KEY.strip() and config.GEMINI_MODEL.strip()
        ):
            return await send(self.provider)

        # Leave time for Gemini within the existing turn and request budgets.
        remaining = self.deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError
        try:
            async with asyncio.timeout(min(remaining, config.LLM_REQUEST_TIMEOUT_SECONDS) / 2):
                return await send("ollama")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in {408, 429, 503, 504}:
                raise
            reason = f"http_{exc.response.status_code}"
        except (TimeoutError, httpx.TimeoutException):
            reason = "timeout"
        logger.warning("Chat switching from Ollama to Gemini reason=%s", reason)
        self.switch_reason = reason
        self.provider = "gemini"
        return await send("gemini")


def _request(provider: Provider, system: str, user: str, temperature: float, max_tokens: int):
    if provider == "ollama":
        return (
            f"{config.OLLAMA_BASE_URL}/api/chat",
            {},
            {
                "model": config.OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "think": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            },
        )
    if provider == "gemini":
        return (
            GEMINI_URL.format(model=config.GEMINI_MODEL),
            {"x-goog-api-key": config.GEMINI_API_KEY.strip()},
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
            },
        )
    return (
        OPENROUTER_URL,
        {"Authorization": f"Bearer {config.OPENROUTER_API_KEY.strip()}"},
        {
            "model": config.OPENROUTER_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )


def _extract_text(provider: Provider, data: dict) -> str:
    if provider == "ollama":
        if "error" in data or data.get("done") is not True or data.get("done_reason") == "length":
            raise ValueError("Ollama did not complete the reply")
        return data["message"]["content"]
    if provider == "gemini":
        return data["candidates"][0]["content"]["parts"][0]["text"]
    return data["choices"][0]["message"]["content"]


def _ollama_schema(value):
    """Convert the Gemini-style nullable keyword to standard JSON Schema."""
    if isinstance(value, list):
        return [_ollama_schema(item) for item in value]
    if isinstance(value, dict):
        schema = {key: _ollama_schema(item) for key, item in value.items() if key != "nullable"}
        if value.get("nullable") and isinstance(schema.get("type"), str):
            schema["type"] = [schema["type"], "null"]
        return schema
    return value


def _gemini_schema(value):
    """Strip JSON Schema keywords unsupported by Gemini's OpenAPI responseSchema."""
    allowed = {"type", "format", "description", "nullable", "enum", "items", "properties", "required"}
    if isinstance(value, list):
        return [_gemini_schema(item) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key not in allowed:
                continue
            if key == "properties" and isinstance(item, dict):
                result[key] = {prop: _gemini_schema(prop_schema) for prop, prop_schema in item.items()}
            else:
                result[key] = _gemini_schema(item)
        return result
    return value


async def generate(
    system: str,
    user: str,
    *,
    temperature: float = 0.1,
    max_tokens: int | None = None,
    http_client: httpx.AsyncClient | None = None,
    provider: Provider | None = None,
) -> str | None:
    """Return the model text, ``None`` when no provider is configured.

    Raises on transport/HTTP/shape errors; callers decide how to degrade.
    """
    provider = provider or configured_provider()
    if provider is None:
        return None
    url, headers, payload = _request(
        provider, system, user, temperature, max_tokens or config.LLM_MAX_OUTPUT_TOKENS
    )

    async def _post(client: httpx.AsyncClient) -> str:
        response = await _send(
            client, provider, url, headers, payload, timeout=config.LLM_REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return _extract_text(provider, response.json()).strip()

    if http_client is not None:
        return await _post(http_client)
    async with httpx.AsyncClient() as client:
        return await _post(client)


async def generate_json(
    system: str,
    user: str,
    *,
    json_schema: dict | None = None,
    max_tokens: int | None = None,
    image_base64: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    provider: Provider | None = None,
) -> dict | None:
    """Structured output: a JSON object, ``None`` when no provider is configured.

    The caller validates the content against the user's message.
    """
    provider = provider or configured_provider()
    if provider is None or (image_base64 is not None and provider not in {"ollama", "gemini"}):
        return None
    url, headers, payload = _request(
        provider, system, user, 0.0, max_tokens or config.LLM_MAX_OUTPUT_TOKENS
    )
    if provider == "ollama":
        payload["format"] = _ollama_schema(json_schema) if json_schema else "json"
        if image_base64 is not None:
            payload["messages"][-1]["images"] = [image_base64]
            payload["options"]["num_ctx"] = 4096
    elif provider == "gemini":
        if image_base64 is not None:
            payload["contents"][0]["parts"].append(
                {"inlineData": {"mimeType": "image/jpeg", "data": image_base64}}
            )
        payload["generationConfig"]["responseMimeType"] = "application/json"
        if json_schema:
            payload["generationConfig"]["responseSchema"] = _gemini_schema(json_schema)
    else:
        payload["response_format"] = {"type": "json_object"}

    async def _post(client: httpx.AsyncClient) -> dict:
        response = await _send(
            client, provider, url, headers, payload, timeout=config.LLM_REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        text = _extract_text(provider, response.json())
        if not isinstance(text, str):
            raise ValueError("Expected text from structured response")
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("Structured output must be a JSON object")
        return value

    if http_client is not None:
        return await _post(http_client)
    async with httpx.AsyncClient() as client:
        return await _post(client)


async def stream_text(
    system: str,
    user: str,
    *,
    temperature: float = 0.1,
    max_tokens: int | None = None,
    http_client: httpx.AsyncClient | None = None,
    route: ChatRoute | None = None,
):
    """Yield provider text for the chat pipeline's sentence checks."""
    provider = configured_provider()
    if provider is None:
        return
    if provider == "ollama":
        # Read the complete answer so a late provider error can use the template
        # before any model text has been sent to the user.
        route = route or ChatRoute(provider, chat_deadline())
        text = await route.run(lambda selected: generate(
            system, user, temperature=temperature, max_tokens=max_tokens,
            http_client=http_client, provider=selected,
        ))
        if text:
            yield text
        return
    url, headers, payload = _request(
        provider, system, user, temperature, max_tokens or config.LLM_MAX_OUTPUT_TOKENS
    )
    if provider == "gemini":
        url = url.replace(":generateContent", ":streamGenerateContent") + "?alt=sse"
    else:
        payload["stream"] = True

    def _chunk(data: dict) -> str:
        if provider == "gemini":
            parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
            return "".join(part.get("text", "") for part in parts)
        choice = (data.get("choices") or [{}])[0]
        return (choice.get("delta") or {}).get("content") or ""

    async def _iterate(client: httpx.AsyncClient):
        response = await _send(
            client, provider, url, headers, payload, timeout=config.LLM_REQUEST_TIMEOUT_SECONDS, stream=True
        )
        async with aclosing(response):
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                text = _chunk(json.loads(body))
                if text:
                    yield text

    if http_client is not None:
        async for piece in _iterate(http_client):
            yield piece
        return
    async with httpx.AsyncClient() as client:
        async for piece in _iterate(client):
            yield piece
