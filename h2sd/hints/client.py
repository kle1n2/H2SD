from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Any


def chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def completion_text(payload: dict[str, Any], allow_reasoning_fallback: bool = True) -> str:
    output_text = payload.get("output_text")
    if isinstance(output_text, str):
        return output_text
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    first = choices[0]
    message = first.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("text")
            )
        reasoning = message.get("reasoning_content")
        if allow_reasoning_fallback and isinstance(reasoning, str):
            return reasoning
    text = first.get("text")
    return text if isinstance(text, str) else ""


@dataclass(frozen=True)
class OpenAIClientConfig:
    base_url: str
    api_key: str
    model: str
    concurrency: int = 128
    max_tokens: int = 65536
    temperature: float = 0.1
    timeout: float = 3600.0
    max_retries: int = 0
    retry_backoff: float = 2.0
    enable_thinking: bool = False
    separate_reasoning: bool = False


class OpenAIChatClient:
    def __init__(self, config: OpenAIClientConfig, transport: Any = None):
        try:
            import httpx
        except ImportError as error:
            raise RuntimeError("httpx is required for OpenAI-compatible hint generation") from error
        self.config = config
        self._httpx = httpx
        self._client = httpx.AsyncClient(
            timeout=config.timeout,
            limits=httpx.Limits(
                max_connections=max(1, config.concurrency),
                max_keepalive_connections=max(1, config.concurrency),
            ),
            transport=transport,
            trust_env=False,
        )

    async def __aenter__(self) -> OpenAIChatClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self._client.aclose()

    async def complete(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        # These are provider extensions, not standard chat-completions fields.
        # Send them only when the caller explicitly opts in.
        if self.config.enable_thinking:
            payload["enable_thinking"] = True
        if self.config.separate_reasoning:
            payload["separate_reasoning"] = True
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        last_error: Exception | None = None
        for retry_index in range(self.config.max_retries + 1):
            try:
                response = await self._client.post(
                    chat_completions_url(self.config.base_url),
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                raw_response = response.json()
                content = completion_text(
                    raw_response,
                    allow_reasoning_fallback=not self.config.separate_reasoning,
                )
                if not content.strip():
                    raise RuntimeError("The hint API returned an empty completion")
                return {"content": content, "raw_response": raw_response}
            except Exception as error:
                last_error = error
                if retry_index >= self.config.max_retries:
                    break
                await asyncio.sleep(self.config.retry_backoff * (2**retry_index) + random.random())
        assert last_error is not None
        raise last_error
