"""Thin LLM client wrapper. Extracts token usage from responses."""

import asyncio
from typing import Any, Awaitable, Callable

import certifi
import httpx
from openai import (
    APIConnectionError,
    APIError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    DefaultAsyncHttpxClient,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice, ChoiceLogprobs
from openai.types.chat.chat_completion_message import FunctionCall
from openai.types.chat.chat_completion_message_custom_tool_call import (
    ChatCompletionMessageCustomToolCall,
    Custom,
)
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)
from pydantic import ValidationError

from rlm.config import ProviderConfig
from rlm.semantic import (
    ACP_EXTENSION_HEADER_NAMES,
    AGENT_SESSION_ID_HEADER,
    MODEL_REQUEST_ID_HEADER,
)
from rlm.types import TokenUsage

IDEMPOTENCY_KEY_HEADER = "Idempotency-Key"
RETRY_COUNT_HEADER = "x-stainless-retry-count"

_RETRYABLE: tuple[type[BaseException], ...] = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
    APIResponseValidationError,
    ValidationError,
    ConnectionResetError,
)

# Widely-spaced delays (seconds) between attempts; total ~5 min wall budget.
_RETRY_DELAYS: tuple[int, ...] = (15, 30, 60, 90, 120)

_STREAM_ERROR_STATUSES = {
    "context_length_exceeded": 400,
    "invalid_request_error": 400,
    "invalid_api_key": 401,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_exceeded": 429,
    "rate_limit_error": 429,
    "server_error": 500,
    "api_error": 500,
    "overloaded_error": 503,
}


class ModelTransportError(Exception):
    """A model connection failed after its transport retries were exhausted."""


def make_client(provider: ProviderConfig) -> AsyncOpenAI:
    """Create an AsyncOpenAI client from an explicit provider configuration."""
    reserved = sorted(
        name
        for name in provider.headers
        if name.lower()
        in {
            IDEMPOTENCY_KEY_HEADER.lower(),
            RETRY_COUNT_HEADER,
            *(header.lower() for header in ACP_EXTENSION_HEADER_NAMES),
        }
    )
    if reserved:
        raise ValueError(f"provider headers contain reserved names: {reserved}")
    return AsyncOpenAI(
        base_url=provider.base_url,
        api_key=provider.api_key,
        max_retries=provider.max_retries,
        default_headers=provider.headers,
        # Minimal task images may lack a system CA bundle.
        http_client=DefaultAsyncHttpxClient(verify=certifi.where()),
    )


def model_call_headers(request_id: str, session_id: str) -> dict[str, str]:
    """Build transport headers for one idempotent, attributable model call.
    `session_id` is the calling agent's session in the tree: the root's is the ACP
    session, each sub-agent's its own."""
    return {
        IDEMPOTENCY_KEY_HEADER: request_id,
        MODEL_REQUEST_ID_HEADER: request_id,
        AGENT_SESSION_ID_HEADER: session_id,
    }


def _append_reasoning_details(
    details: list[dict],
    detail_parts: dict[int, tuple[str, list[str]]],
    delta: list[dict],
) -> None:
    # Provider reasoning blocks may omit indexes and repeat stable IDs on each delta.
    for detail in delta:
        previous = details[-1] if details else {}
        field = {"reasoning.text": "text", "reasoning.summary": "summary"}.get(
            detail.get("type")
        )
        if (
            field
            and detail.get("type") == previous.get("type")
            and all(
                previous.get(key) is None
                or detail.get(key) is None
                or previous[key] == detail[key]
                for key in ("id", "index", "format")
            )
        ):
            detail_parts.setdefault(
                len(details) - 1,
                (field, [previous.get(field) or ""]),
            )[1].append(detail.get(field) or "")
            for key in ("id", "index", "format", "signature"):
                if detail.get(key) is not None:
                    previous[key] = detail[key]
        else:
            details.append(dict(detail))


class _ExtraAccumulator:
    """Linear-time recursive accumulator for arbitrary extra delta fields."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.str_parts: dict[str, list[str]] = {}
        self.nested: dict[str, _ExtraAccumulator] = {}

    def feed(self, key: str, value: Any) -> None:
        if value is None:
            return
        if key in self.str_parts:
            if isinstance(value, str):
                self.str_parts[key].append(value)
                return
            self.str_parts.pop(key)
        if key in self.nested:
            if isinstance(value, dict):
                self.nested[key].feed_dict(value)
                return
            self.nested.pop(key)
        if key not in self.values:
            if isinstance(value, str):
                self.str_parts[key] = [value]
                return
            if isinstance(value, dict):
                child = _ExtraAccumulator()
                child.feed_dict(value)
                self.nested[key] = child
                return
            self.values[key] = list(value) if isinstance(value, list) else value
            return
        existing = self.values[key]
        if isinstance(existing, list) and isinstance(value, list):
            existing.extend(value)
        elif isinstance(value, str):
            self.values.pop(key)
            self.str_parts[key] = [value]
        elif isinstance(value, dict):
            self.values.pop(key)
            child = _ExtraAccumulator()
            child.feed_dict(value)
            self.nested[key] = child
        else:
            self.values[key] = value

    def feed_dict(self, mapping: dict[str, Any]) -> None:
        for key, value in mapping.items():
            self.feed(key, value)

    def build(self) -> dict[str, Any]:
        result: dict[str, Any] = dict(self.values)
        for key, parts in self.str_parts.items():
            result[key] = "".join(parts)
        for key, child in self.nested.items():
            result[key] = child.build()
        return result


class _ToolCallAccumulator:
    def __init__(self) -> None:
        self.id_parts: list[str] = []
        self.type: str | None = None
        self.name_parts: list[str] = []
        self.arguments_parts: list[str] = []
        self.function_extras = _ExtraAccumulator()
        self.custom_name_parts: list[str] = []
        self.custom_input_parts: list[str] = []
        self.custom_extras = _ExtraAccumulator()
        self.extras = _ExtraAccumulator()

    def feed(self, delta: Any) -> None:
        if delta.id is not None:
            self.id_parts.append(delta.id)
        if delta.type is not None:
            self.type = delta.type
        if delta.function is not None:
            if delta.function.name is not None:
                self.name_parts.append(delta.function.name)
            if delta.function.arguments is not None:
                self.arguments_parts.append(delta.function.arguments)
            if delta.function.model_extra:
                self.function_extras.feed_dict(delta.function.model_extra)
        extras = delta.model_extra or {}
        if extras:
            custom = extras.get("custom")
            if isinstance(custom, dict):
                if self.type is None:
                    self.type = "custom"
                if custom.get("name") is not None:
                    self.custom_name_parts.append(custom["name"])
                if custom.get("input") is not None:
                    self.custom_input_parts.append(custom["input"])
                for key, value in custom.items():
                    if key not in ("name", "input"):
                        self.custom_extras.feed(key, value)
            for key, value in extras.items():
                if key != "custom":
                    self.extras.feed(key, value)

    def build(self) -> Any:
        extras = self.extras.build()
        call_id = "".join(self.id_parts)
        if self.type == "custom":
            return ChatCompletionMessageCustomToolCall.model_construct(
                id=call_id,
                type="custom",
                custom=Custom.model_construct(
                    name="".join(self.custom_name_parts),
                    input="".join(self.custom_input_parts),
                    **self.custom_extras.build(),
                ),
                **extras,
            )
        return ChatCompletionMessageToolCall.model_construct(
            id=call_id,
            type=self.type or "function",
            function=Function.model_construct(
                name="".join(self.name_parts),
                arguments="".join(self.arguments_parts),
                **self.function_extras.build(),
            ),
            **extras,
        )


class _ChoiceAccumulator:
    def __init__(self, index: int) -> None:
        self.index = index
        self.role: str | None = None
        self.content_parts: list[str] | None = None
        self.refusal_parts: list[str] | None = None
        self.function_call_name: list[str] | None = None
        self.function_call_args: list[str] | None = None
        self.tool_calls: dict[int, _ToolCallAccumulator] = {}
        self.reasoning_parts: list[str] = []
        self.reasoning_content_parts: list[str] = []
        self.reasoning_details: list[dict] = []
        self.reasoning_detail_parts: dict[int, tuple[str, list[str]]] = {}
        self.extras = _ExtraAccumulator()
        self.finish_reason: str | None = None
        self.logprobs_seen = False
        self.logprobs_content: list[Any] | None = None
        self.logprobs_refusal: list[Any] | None = None

    def feed(self, choice: Any) -> None:
        delta = choice.delta
        if delta.role:
            self.role = delta.role
        if delta.content is not None:
            if self.content_parts is None:
                self.content_parts = []
            self.content_parts.append(delta.content)
        if delta.refusal is not None:
            if self.refusal_parts is None:
                self.refusal_parts = []
            self.refusal_parts.append(delta.refusal)
        audio = getattr(delta, "audio", None)
        if audio is not None:
            # Declared field on openai>=3.x ChoiceDelta (extra dict on 2.x).
            audio_dict = (
                audio
                if isinstance(audio, dict)
                else audio.model_dump(exclude_none=True)
            )
            self.extras.feed("audio", audio_dict)
        if delta.function_call is not None:
            if delta.function_call.name is not None:
                if self.function_call_name is None:
                    self.function_call_name = []
                self.function_call_name.append(delta.function_call.name)
            if delta.function_call.arguments is not None:
                if self.function_call_args is None:
                    self.function_call_args = []
                self.function_call_args.append(delta.function_call.arguments)
        for tool_delta in delta.tool_calls or ():
            slot = self.tool_calls.get(tool_delta.index)
            if slot is None:
                slot = _ToolCallAccumulator()
                self.tool_calls[tool_delta.index] = slot
            slot.feed(tool_delta)

        extras = delta.model_extra
        if extras:
            for key, value in extras.items():
                if value is None:
                    continue
                if key == "reasoning":
                    if value:
                        self.reasoning_parts.append(value)
                elif key == "reasoning_content":
                    if value:
                        self.reasoning_content_parts.append(value)
                elif key == "reasoning_details":
                    if value:
                        _append_reasoning_details(
                            self.reasoning_details,
                            self.reasoning_detail_parts,
                            value,
                        )
                elif key == "audio":
                    continue
                else:
                    self.extras.feed(key, value)

        if choice.finish_reason:
            self.finish_reason = choice.finish_reason

        if choice.logprobs is not None:
            self.logprobs_seen = True
            if choice.logprobs.content is not None:
                if self.logprobs_content is None:
                    self.logprobs_content = []
                self.logprobs_content.extend(choice.logprobs.content)
            if choice.logprobs.refusal is not None:
                if self.logprobs_refusal is None:
                    self.logprobs_refusal = []
                self.logprobs_refusal.extend(choice.logprobs.refusal)

    def build(self) -> Choice:
        message_kwargs = self.extras.build()
        if self.reasoning_parts:
            message_kwargs["reasoning"] = "".join(self.reasoning_parts)
        if self.reasoning_content_parts:
            message_kwargs["reasoning_content"] = "".join(self.reasoning_content_parts)
        if self.reasoning_details:
            for detail_index, (
                content_field,
                parts,
            ) in self.reasoning_detail_parts.items():
                self.reasoning_details[detail_index][content_field] = "".join(parts)
            message_kwargs["reasoning_details"] = self.reasoning_details

        function_call = None
        if self.function_call_name is not None or self.function_call_args is not None:
            function_call = FunctionCall.model_construct(
                name="".join(self.function_call_name or ()),
                arguments="".join(self.function_call_args or ()),
            )
        tool_calls = (
            [self.tool_calls[idx].build() for idx in sorted(self.tool_calls)]
            if self.tool_calls
            else None
        )
        message = ChatCompletionMessage.model_construct(
            role=self.role or "assistant",
            content=(
                "".join(self.content_parts) if self.content_parts is not None else None
            ),
            refusal=(
                "".join(self.refusal_parts) if self.refusal_parts is not None else None
            ),
            function_call=function_call,
            tool_calls=tool_calls,
            **message_kwargs,
        )
        logprobs = (
            ChoiceLogprobs.model_construct(
                content=self.logprobs_content,
                refusal=self.logprobs_refusal,
            )
            if self.logprobs_seen
            else None
        )
        return Choice.model_construct(
            index=self.index,
            finish_reason=self.finish_reason,
            message=message,
            logprobs=logprobs,
        )


def _stream_error_status(body: dict) -> int:
    # Explicit HTTP statuses take precedence over symbolic provider codes and types.
    for key in ("status_code", "code"):
        value = str(body.get(key))
        if value.isdigit() and 400 <= int(value) <= 599:
            return int(value)
    for key in ("code", "type"):
        value = body.get(key)
        if isinstance(value, str) and value in _STREAM_ERROR_STATUSES:
            return _STREAM_ERROR_STATUSES[value]
    return 502


async def stream_completion(client: AsyncOpenAI, **request: Any) -> ChatCompletion:
    """Consume one complete model attempt before returning or releasing its slot."""
    stream = await client.chat.completions.create(
        **request, stream=True, stream_options={"include_usage": True}
    )
    head = None
    choices: dict[int, _ChoiceAccumulator] = {}
    usage = None
    system_fingerprint = None
    service_tier = None
    try:
        async with stream:
            async for chunk in stream:
                if chunk.object != "chat.completion.chunk":
                    continue
                if head is None:
                    head = chunk
                if chunk.usage is not None:
                    usage = chunk.usage
                if chunk.system_fingerprint is not None:
                    system_fingerprint = chunk.system_fingerprint
                if chunk.service_tier is not None:
                    service_tier = chunk.service_tier
                for choice in chunk.choices:
                    if choice.finish_reason == "error":
                        raise APIConnectionError(
                            message=f"Model stream failed: {chunk.model_dump_json()}",
                            request=stream.response.request,
                        )
                    acc = choices.get(choice.index)
                    if acc is None:
                        acc = _ChoiceAccumulator(choice.index)
                        choices[choice.index] = acc
                    acc.feed(choice)
    except httpx.TransportError as error:
        raise APIConnectionError(
            message=str(error), request=stream.response.request
        ) from error
    except APIError as error:
        if type(error) is not APIError:
            raise
        # The SDK reports HTTP-200 SSE error events as a plain APIError.
        body = error.body if isinstance(error.body, dict) else {}
        status = _stream_error_status(body)
        error_type = (
            RateLimitError
            if status == 429
            else NotFoundError
            if status == 404
            else InternalServerError
            if status >= 500
            else APIStatusError
        )
        raise error_type(
            str(error),
            response=httpx.Response(status, request=stream.response.request),
            body=error.body,
        ) from error
    if (
        head is None
        or not choices
        or any(acc.finish_reason is None for acc in choices.values())
    ):
        raise APIConnectionError(
            message="Model stream ended before a completion finished",
            request=stream.response.request,
        )
    # No structured-output parsing: length-limited replies belong to compaction.
    return ChatCompletion.model_construct(
        id=head.id,
        object="chat.completion",
        created=head.created,
        model=head.model,
        choices=[choices[idx].build() for idx in sorted(choices)],
        usage=usage,
        system_fingerprint=system_fingerprint,
        service_tier=service_tier,
    )


async def call_with_retries(
    func: Callable[..., Awaitable[Any]], /, **kwargs: Any
) -> Any:
    """Call ``func(**kwargs)`` with widely-spaced retries on transient errors.

    Extends the SDK's retry set with ``NotFoundError`` to ride out intermittent
    tunnel/proxy 404s that the SDK itself does not retry.
    """
    for attempt in range(len(_RETRY_DELAYS) + 1):
        if attempt:
            await asyncio.sleep(_RETRY_DELAYS[attempt - 1])
        attempt_kwargs = kwargs
        if attempt:
            attempt_kwargs = dict(kwargs)
            headers = dict(attempt_kwargs.get("extra_headers") or {})
            headers[RETRY_COUNT_HEADER] = str(attempt)
            attempt_kwargs["extra_headers"] = headers
        try:
            return await func(**attempt_kwargs)
        except _RETRYABLE as error:
            if attempt == len(_RETRY_DELAYS):
                if isinstance(error, (APIConnectionError, ConnectionResetError)):
                    raise ModelTransportError(
                        f"{type(error).__name__}: {error}"
                    ) from error
                raise


def extract_usage(response) -> TokenUsage:
    """Extract token usage from an API response."""
    usage = response.usage
    if usage is None:
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=usage.prompt_tokens or 0,
        completion_tokens=usage.completion_tokens or 0,
    )
