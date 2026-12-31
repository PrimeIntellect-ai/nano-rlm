"""Built-in web search, brokered by the supervisor."""

from __future__ import annotations

import os
from typing import Literal

import httpx

from rlm.network import NetworkBlocklist, network_url_is_blocked

SERPER_URL = "https://google.serper.dev/search"
ECO_URL = "https://ydc-index.io/v1/eco_search"

SearchProvider = Literal["serper", "eco", "parallel"]


def format_results(results, query: str) -> str:
    sections: list[str] = []
    for i, result in enumerate(results, 1):
        title = (result.get("title") or "").strip() or "Untitled"
        lines = [f"Result {i}: {title}"]
        link = (result.get("link") or "").strip()
        if link:
            lines.append(f"URL: {link}")
        snippet = (result.get("snippet") or "").strip()
        if snippet:
            lines.append(f"  - {snippet}")
        sections.append("\n".join(lines))
    if not sections:
        return f"No results returned for query: {query}"
    return "\n\n---\n\n".join(sections)


def search(
    query: str,
    num_results: int = 5,
    *,
    api_key: str | None = None,
    network_block: NetworkBlocklist = (),
) -> str:
    """Run a synchronous Serper web search and return formatted results."""
    if api_key is None:
        api_key = os.environ.get("SERPER_API_KEY", "")
    if not api_key:
        return "Error: SERPER_API_KEY environment variable is not set"
    try:
        response = httpx.post(
            SERPER_URL,
            json={"q": query},
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            timeout=45,
        )
        response.raise_for_status()
    except Exception:
        raise RuntimeError("web search is unavailable") from None
    organic = response.json().get("organic") or []
    return _format_search_results(organic, query, num_results, network_block)


async def run_with_api_key(
    api_key: str | None,
    query: str,
    *,
    num_results: int = 5,
    network_block: NetworkBlocklist = (),
    provider: SearchProvider = "serper",
) -> str:
    """Run a web search and return formatted results.

    Args:
        query: Web search query.
        num_results: Number of results to return.
        provider: The search provider. Parallel ignores ``api_key``.

    Returns:
        One formatted text string containing titles, URLs, and snippets.
    """
    if provider == "parallel":
        from rlm.skills._parallel import parallel_results

        try:
            results = await parallel_results(query)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                delay = exc.response.headers.get("retry-after", "")
                hint = (
                    f" Retry after {delay} seconds."
                    if delay.isdecimal() and len(delay) <= 8
                    else ""
                )
                raise RuntimeError(f"web search rate limited.{hint}") from None
            raise RuntimeError("web search is unavailable") from None
        except Exception:
            raise RuntimeError("web search is unavailable") from None
        return _format_search_results(results, query, num_results, network_block)

    match provider:
        case "serper":
            key_name, fetch = "SERPER_API_KEY", _serper_results
        case "eco":
            key_name, fetch = "YOU_API_KEY", _eco_results
    if not api_key:
        return f"Error: {key_name} environment variable is not set"
    try:
        async with httpx.AsyncClient() as client:
            results = await fetch(client, api_key, query)
    except Exception:
        raise RuntimeError("web search is unavailable") from None
    return _format_search_results(results, query, num_results, network_block)


async def run(
    query: str, *, num_results: int = 5, network_block: NetworkBlocklist = ()
) -> str:
    """Run search directly using ``SERPER_API_KEY`` from the current process."""
    return await run_with_api_key(
        os.environ.get("SERPER_API_KEY"),
        query,
        num_results=num_results,
        network_block=network_block,
    )


async def _serper_results(
    client: httpx.AsyncClient, api_key: str, query: str
) -> list[dict]:
    response = await client.post(
        SERPER_URL,
        json={"q": query},
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        timeout=45,
    )
    response.raise_for_status()
    return response.json().get("organic") or []


async def _eco_results(
    client: httpx.AsyncClient, api_key: str, query: str
) -> list[dict]:
    """Eco Search web results mapped onto Serper's ``title``/``link``/``snippet``."""
    response = await client.get(
        ECO_URL, params={"query": query}, headers={"X-API-Key": api_key}, timeout=45
    )
    response.raise_for_status()
    return [
        {
            "title": result.get("title"),
            "link": result.get("url"),
            "snippet": result.get("description"),
        }
        for result in (response.json().get("results") or {}).get("web") or []
    ]


def _format_search_results(
    results: list[dict],
    query: str,
    num_results: int,
    network_block: NetworkBlocklist,
) -> str:
    if network_block:
        results = [
            result
            for result in results
            if not network_url_is_blocked(network_block, result.get("link"))
        ]
    return format_results(results[:num_results], query)
