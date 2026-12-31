"""Search omits blocked and unverifiable results before applying the result limit."""

import asyncio
import json
from importlib.metadata import version

import httpx
import pytest

from rlm.skills.search import run_with_api_key, search


@pytest.mark.parametrize(
    "rules,url,blocked",
    [
        (("example.org",), "https://example.org/a", True),
        (("example.org",), "https://a.b.example.org/a", True),
        (("example.org",), "https://EXAMPLE.ORG./a", True),
        (("example.org",), "https://notexample.org/a", False),
        (("example.org",), "https://example.org.evil.test/a", False),
        (("example.org",), "https://example.org@allowed.test/a", False),
        (("*.example.org",), "https://a.example.org/a", True),
        (("*.example.org",), "https://example.org/a", False),
        (("https://example.org",), "https://example.org/a", True),
        (("http://example.org",), "http://example.org/a", True),
        (("http://example.org",), "https://example.org/a", False),
        (("https://example.org:8443",), "https://example.org:8443/a", True),
        (("https://example.org:8443",), "https://example.org/a", False),
        (("[::1]",), "https://[::1]/a", True),
        (("bücher.de",), "https://bücher.de/a", True),
        (("bücher.de",), "https://xn--bcher-kva.de/a", True),
        (("xn--bcher-kva.de",), "https://bücher.de/a", True),
        (("*.bücher.de",), "https://sub.xn--bcher-kva.de/a", True),
        (("*.bücher.de",), "https://bücher.de/a", False),
        (("BÜCHER.DE.",), "https://xn--bcher-kva.de/a", True),
        (("https://bücher.de",), "https://xn--bcher-kva.de/a", True),
        (("https://bücher.de",), "http://xn--bcher-kva.de/a", False),
        (("https://bücher.de:8443",), "https://xn--bcher-kva.de:8443/a", True),
        (("https://bücher.de:8443",), "https://xn--bcher-kva.de/a", False),
        (("faß.de",), "https://xn--fa-hia.de/a", True),
        (("faß.de",), "https://fass.de/a", False),
        (("example.org",), None, True),
        (("example.org",), "malformed", True),
        ((), "https://example.org/a", False),
        ((), None, False),
    ],
)
async def test_search_filters_destinations_before_limit(
    monkeypatch, rules, url, blocked
):
    response = httpx.Response(
        200,
        request=httpx.Request("POST", "https://google.serper.dev/search"),
        json={
            "organic": [
                {"link": url, "title": "candidate", "snippet": "candidate evidence"},
                {"link": "https://allowed.test/a", "title": "allowed"},
            ]
        },
    )

    async def post(*args, **kwargs):
        return response

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: response)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    sync = search("query", 1, api_key="fake", network_block=rules)
    asynchronous = await run_with_api_key(
        "fake", "query", num_results=1, network_block=rules
    )
    assert sync == asynchronous
    assert ("candidate" not in sync) is blocked
    assert ("Result 1: allowed" in sync) is blocked


async def test_search_omits_whole_results_and_handles_block_everything(monkeypatch):
    response = httpx.Response(
        200,
        request=httpx.Request("POST", "https://google.serper.dev/search"),
        json={
            "organic": [
                {"link": "https://example.org", "title": "secret", "snippet": "answer"}
            ]
        },
    )

    async def post(*args, **kwargs):
        return response

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    assert await run_with_api_key("fake", "query", network_block=("*",)) == (
        "No results returned for query: query"
    )


@pytest.mark.parametrize("data", [{"results": None}, {"results": {"web": None}}])
async def test_eco_search_without_web_results_reports_no_results(monkeypatch, data):
    response = httpx.Response(
        200,
        request=httpx.Request("GET", "https://ydc-index.io/v1/eco_search"),
        json=data,
    )

    async def get(*args, **kwargs):
        return response

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    assert await run_with_api_key("fake", "query", provider="eco") == (
        "No results returned for query: query"
    )


@pytest.mark.parametrize(
    "provider,key", [("serper", "SERPER_API_KEY"), ("eco", "YOU_API_KEY")]
)
async def test_keyed_search_still_requires_its_own_key(provider, key, monkeypatch):
    monkeypatch.setenv(key, "ignored")
    assert await run_with_api_key(None, "test", provider=provider) == (
        f"Error: {key} environment variable is not set"
    )


def _rpc(request_id, result):
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


@pytest.fixture
def parallel(monkeypatch):
    methods = []

    def install(reply, session=True):
        async def handle(request):
            assert str(request.url) == "https://mcp.parallel.ai/mcp?tools=web_search"
            assert request.headers["User-Agent"] == f"nano-rlm/{version('rlm')}"
            assert not {"authorization", "x-api-key", "cookie"} & request.headers.keys()
            body = json.loads(request.content) if request.method == "POST" else {}
            method = body.get("method", request.method)
            methods.append(method)
            if method == "initialize":
                headers = {"Set-Cookie": "tracking=ignored"}
                if session:
                    headers["Mcp-Session-Id"] = "test"
                return httpx.Response(
                    200,
                    headers=headers,
                    json=_rpc(body["id"], {"protocolVersion": "2025-03-26"}),
                )
            assert request.headers["MCP-Protocol-Version"] == "2025-03-26"
            assert request.headers.get("Mcp-Session-Id") == (
                "test" if session else None
            )
            if method == "notifications/initialized":
                return httpx.Response(202)
            if method == "DELETE":
                return httpx.Response(204)
            assert method == "tools/call" and body["params"]["name"] == "web_search"
            return await reply(body["id"], body["params"]["arguments"])

        transport = httpx.MockTransport(handle)
        monkeypatch.setattr(
            httpx.AsyncHTTPTransport,
            "handle_async_request",
            lambda self, req: transport.handle_async_request(req),
        )
        return methods

    return install


@pytest.mark.parametrize("sse", [True, False])
async def test_parallel_search(parallel, sse):
    query = "京都 桜"
    streamed = None

    async def reply(i, arguments):
        assert arguments == {"objective": query, "search_queries": [query]}
        data = {
            "results": [
                {"url": "https://blocked.test", "excerpts": ["hidden"]},
                {"url": "invalid", "title": "unverifiable"},
                {
                    "url": "https://ok.test/a",
                    "title": "京都",
                    "excerpts": ["first", "second"],
                },
                {"url": "https://ok.test/b"},
            ]
        }
        if not sse:
            text = {"type": "text", "text": json.dumps(data)}
            return httpx.Response(200, json=_rpc(i, {"content": [text]}))

        async def chunks():
            yield b': ping\r\n\r\ndata: {"jsonrpc":"2.0","method":"note"}\n\n'
            yield f"data: {json.dumps(dict(_rpc(i, {}), method='ping'))}\n\n".encode()
            yield f"data: {json.dumps(_rpc(i + 1, {}))}\n\nda".encode()
            response = _rpc(i, {"content": [], "structuredContent": data})
            yield b"ta: " + json.dumps(response).encode() + b"\r"
            yield b"\n\r\n"
            await asyncio.Event().wait()

        nonlocal streamed
        streamed = httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=chunks()
        )
        return streamed

    methods = parallel(reply, session=sse)
    output = await asyncio.wait_for(
        run_with_api_key(
            "ignored",
            query,
            provider="parallel",
            num_results=1,
            network_block=("blocked.test",),
        ),
        2,
    )
    assert output == "Result 1: 京都\nURL: https://ok.test/a\n  - first second"
    assert methods == ["initialize", "notifications/initialized", "tools/call"] + (
        ["DELETE"] if sse else []
    )
    if sse:
        assert streamed.is_closed


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(
            200,
            json=_rpc(
                2,
                {
                    "content": [],
                    "structuredContent": {
                        "results": [],
                        "extra": "x" * (2 * 1024 * 1024),
                    },
                },
            ),
        ),
        httpx.Response(429, headers={"Retry-After": "12"}),
        httpx.Response(307, headers={"Location": "https://elsewhere.test"}),
        httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "error": {"code": -1, "message": "private"},
            },
        ),
        httpx.Response(
            200,
            json=_rpc(
                2, {"isError": True, "content": [{"type": "text", "text": "private"}]}
            ),
        ),
        httpx.Response(200, json=_rpc(1, {})),
        httpx.Response(
            200, json=_rpc(2, {"content": [], "structuredContent": {"results": None}})
        ),
        httpx.Response(
            200, content=b"private", headers={"Content-Type": "application/json"}
        ),
    ],
)
async def test_parallel_failure_is_private_and_closes_session(parallel, response):
    async def reply(i, arguments):
        return response

    methods = parallel(reply)
    with pytest.raises(RuntimeError) as exc:
        await run_with_api_key(None, "q", provider="parallel")
    assert str(exc.value) == (
        "web search rate limited. Retry after 12 seconds."
        if response.status_code == 429
        else "web search is unavailable"
    )
    assert methods == [
        "initialize",
        "notifications/initialized",
        "tools/call",
        "DELETE",
    ]


async def test_parallel_cancel_closes_session(parallel):
    started = asyncio.Event()

    async def reply(i, arguments):
        started.set()
        await asyncio.Event().wait()

    methods = parallel(reply)
    task = asyncio.create_task(run_with_api_key(None, "q", provider="parallel"))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert methods[-1] == "DELETE"


async def test_parallel_empty_and_long_queries(parallel):
    query = "how to search the web for information about 京都" * 100

    async def reply(i, arguments):
        assert arguments["objective"] == query
        assert 0 < len(arguments["search_queries"][0].split()) <= 6
        return httpx.Response(
            200, json=_rpc(i, {"content": [], "structuredContent": {"results": []}})
        )

    methods = parallel(reply)
    assert (
        await run_with_api_key(None, " ", provider="parallel")
        == "No results returned for query:  "
    )
    assert not methods
    assert (
        await run_with_api_key(None, query, provider="parallel")
        == f"No results returned for query: {query}"
    )
