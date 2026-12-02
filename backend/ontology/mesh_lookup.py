"""MeSH vocabulary lookup over MCP.

The disease ontology is anchored to MeSH 2026, so being able to resolve a clinical
term to a MeSH descriptor is directly useful: it validates a term before it is used
as a candidate, and it surfaces the official descriptor a clinician would recognise.

This is an MCP use that is *not* evidence retrieval — the same server, a different
tool. Lookups are cached because the vocabulary does not change during a session.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.evidence.mcp import McpClient, McpConfig

logger = logging.getLogger(__name__)

MESH_TOOL = "pubmed_lookup_mesh"


class MeshLookup:
    def __init__(self, config: McpConfig | None = None, *, server_name: str = "pubmed") -> None:
        self._config = config or McpConfig.load()
        self._server_name = server_name
        self._client: McpClient | None = None
        self._cache: dict[str, list[dict[str, Any]]] = {}
        self._last_error: str | None = None

    def _client_for_server(self) -> McpClient | None:
        if self._client is not None:
            return self._client
        spec = next((server for server in self._config.servers if server.name == self._server_name and server.enabled), None)
        if spec is None:
            return None
        self._client = McpClient(spec.name, spec.url, timeout_s=spec.timeout_s)
        return self._client

    @property
    def available(self) -> bool:
        return self._client_for_server() is not None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def lookup(self, term: str, *, limit: int = 5) -> list[dict[str, Any]]:
        key = term.strip().lower()
        if not key:
            return []
        if key in self._cache:
            return self._cache[key]

        client = self._client_for_server()
        if client is None:
            self._last_error = "no MeSH-capable MCP server is configured"
            return []

        try:
            result = await client.call_tool(MESH_TOOL, {"query": term, "maxResults": limit})
        except Exception as error:  # pragma: no cover - network dependent
            self._last_error = str(error)
            logger.info("MeSH lookup failed: %s", error)
            return []

        entries = self._parse(result)
        self._cache[key] = entries
        self._last_error = None
        return entries

    @staticmethod
    def _parse(result: dict[str, Any]) -> list[dict[str, Any]]:
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            for value in structured.values():
                if isinstance(value, list) and value and isinstance(value[0], dict):
                    return [
                        {
                            "descriptor": item.get("descriptor") or item.get("name") or item.get("label"),
                            "ui": item.get("ui") or item.get("descriptorUi") or item.get("id"),
                            "tree_numbers": item.get("treeNumbers") or item.get("tree_numbers") or [],
                            "scope_note": item.get("scopeNote") or item.get("scope_note"),
                        }
                        for item in value
                    ]
        text = "\n".join(
            part.get("text", "") for part in result.get("content", []) if isinstance(part, dict)
        )
        # Fall back to the descriptor headings the tool prints.
        entries: list[dict[str, Any]] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("###") or stripped.startswith("**Descriptor"):
                entries.append({"descriptor": stripped.lstrip("#* ").strip(), "ui": None, "tree_numbers": []})
        return entries

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
