"""One anonymous web_search call per session, with bounded response bodies."""

import asyncio
import json
from contextlib import suppress
from importlib.metadata import version

import httpx
from mcp import types
from mcp.shared.version import SUPPORTED_PROTOCOL_VERSIONS
from pydantic import AnyHttpUrl, BaseModel, ValidationError

_URL = "https://mcp.parallel.ai/mcp?tools=web_search"
_VERSION = version("rlm")


class _Hit(BaseModel):
    url: AnyHttpUrl
    title: str | None = None
    excerpts: list[str] | None = None


async def _messages(response: httpx.Response):
    async def bounded():
        remaining = 2 * 1024 * 1024
        async for chunk in response.aiter_bytes():
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("MCP response too large")
            yield chunk

    media_type = response.headers.get("content-type", "").partition(";")[0].lower()
    if media_type == "application/json":
        yield json.loads(b"".join([chunk async for chunk in bounded()]))
    elif media_type == "text/event-stream":
        # Decode UTF-8 and line boundaries across transport chunks.
        lines = httpx.Response(200, content=bounded())
        data = []
        event = ""
        async for line in lines.aiter_lines():
            if not line:
                if any(data) and event in ("", "message"):
                    yield json.loads("\n".join(data))
                data = []
                event = ""
            elif line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            elif line.startswith("event:"):
                event = line[6:].strip()


async def _post(client: httpx.AsyncClient, method: str, params: dict, rpc_id=None):
    client.cookies.clear()
    request = {"jsonrpc": "2.0", "method": method, "params": params}
    if rpc_id is not None:
        request["id"] = rpc_id
    async with client.stream("POST", _URL, json=request) as response:
        response.raise_for_status()
        if method == "initialize" and (
            session := response.headers.get("mcp-session-id")
        ):
            client.headers["Mcp-Session-Id"] = session
        if rpc_id is None:
            return
        async for message in _messages(response):
            if (
                "method" in message
                or type(message.get("id")) is not int
                or message["id"] != rpc_id
            ):
                continue
            if "error" in message:
                raise ValueError("MCP request failed")
            return types.JSONRPCResponse.model_validate(message).result
        raise ValueError("Missing MCP response")


async def _search(client: httpx.AsyncClient, query: str) -> list[dict]:
    init = await _post(
        client,
        "initialize",
        {
            "protocolVersion": types.LATEST_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "nano-rlm", "version": _VERSION},
        },
        1,
    )
    protocol = init["protocolVersion"]
    if protocol not in SUPPORTED_PROTOCOL_VERSIONS:
        raise ValueError("Unsupported MCP version")
    client.headers["MCP-Protocol-Version"] = protocol
    await _post(client, "notifications/initialized", {})
    result = await _post(
        client,
        "tools/call",
        {
            "name": "web_search",
            "arguments": {
                "objective": query,
                "search_queries": [" ".join(query.split()[:6])],
            },
        },
        2,
    )
    tool = types.CallToolResult.model_validate(result)
    if tool.isError:
        raise ValueError("Search tool failed")
    payload = tool.structuredContent
    if payload is None:
        payload = json.loads(
            next(b.text for b in tool.content if isinstance(b, types.TextContent))
        )
    hits = payload["results"]
    if not isinstance(hits, list):
        raise ValueError("Invalid search results")
    results = []
    for item in hits:
        try:
            hit = _Hit.model_validate(item)
        except ValidationError:
            continue
        results.append(
            {
                "link": item["url"],
                "title": hit.title,
                "snippet": " ".join(hit.excerpts or []),
            }
        )
    return results


async def _delete_session(client: httpx.AsyncClient) -> None:
    client.cookies.clear()
    async with client.stream("DELETE", _URL):
        pass


async def parallel_results(query: str) -> list[dict]:
    if not query.strip():
        return []
    headers = {
        "User-Agent": f"nano-rlm/{_VERSION}",
        "Accept": "application/json, text/event-stream",
    }
    async with httpx.AsyncClient(headers=headers, timeout=45) as client:
        try:
            return await asyncio.wait_for(_search(client, query.strip()), 45)
        finally:
            if "mcp-session-id" in client.headers:
                # A failed cleanup must not replace a result or cancellation.
                with suppress(httpx.HTTPError, asyncio.TimeoutError):
                    await asyncio.wait_for(_delete_session(client), 3)
