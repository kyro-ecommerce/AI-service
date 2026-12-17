"""The one LLM client used by requirement interpretation and answer writing.

Ollama is the default. The caller handles provider failure with a deterministic
reply. Hosted providers require explicit selection and credentials.
"""

from __future__ import annotations

import json
from typing import Literal

import httpx

from app.core import config

Provider = Literal["ollama", "gemini", "openrouter"]
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def configured_provider() -> Provider | None:
    if config.LLM_PROVIDER == "ollama" and config.OLLAMA_BASE_URL and config.OLLAMA_MODEL:
        return "ollama"
    if config.LLM_PROVIDER == "gemini" and config.GEMINI_API_KEY.strip():
        return "gemini"
    if config.LLM_PROVIDER == "openrouter" and config.OPENROUTER_API_KEY.strip():
        return "openrouter"
    return None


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
    temperature: float = 0.3,
    max_tokens: int | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> str | None:
    """Return the model text, ``None`` when no provider is configured.

    Raises on transport/HTTP/shape errors; callers decide how to degrade.
    """
    provider = configured_provider()
    if provider is None:
        return None
    url, headers, payload = _request(
        provider, system, user, temperature, max_tokens or config.LLM_MAX_OUTPUT_TOKENS
    )

    async def _post(client: httpx.AsyncClient) -> str:
        response = await client.post(
            url, headers=headers, json=payload, timeout=config.LLM_REQUEST_TIMEOUT_SECONDS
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
) -> dict | None:
    """Structured output: a JSON object, ``None`` when no provider is configured.

    The caller validates the content against the user's message.
    """
    provider = configured_provider()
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
        timeout = config.LLM_REQUEST_TIMEOUT_SECONDS
        if image_base64:
            timeout = max(timeout, 75.0)
        response = await client.post(
            url, headers=headers, json=payload, timeout=timeout
        )
        response.raise_for_status()
        text = _extract_text(provider, response.json()).strip()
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
    temperature: float = 0.3,
    max_tokens: int | None = None,
    http_client: httpx.AsyncClient | None = None,
):
    """Yield provider text for the chat pipeline's sentence checks."""
    provider = configured_provider()
    if provider is None:
        return
    if provider == "ollama":
        # Read the complete answer so a late provider error can use the template
        # before any model text has been sent to the user.
        text = await generate(system, user, temperature=temperature, max_tokens=max_tokens, http_client=http_client)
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
        async with client.stream(
            "POST", url, headers=headers, json=payload, timeout=config.LLM_REQUEST_TIMEOUT_SECONDS
        ) as response:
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
