"""MCP evidence source.

Rather than hand-rolling an HTTP adapter per service, evidence retrieval can be
delegated to any Model Context Protocol server. The mapping from a source *kind*
(guideline, systematic review, trial, product information, local protocol) to a
server *tool* is declarative (`mcp_servers.yaml`), so swapping or adding servers is
configuration rather than code.

Protocol notes this client handles, verified against a live server:

* Streamable HTTP with Server-Sent Events. One HTTP response can carry several
  messages — progress notifications followed by the result — so the reply is
  matched on JSON-RPC ``id``, never assumed to be the first frame.
* ``Mcp-Session-Id`` is optional; some servers are stateless and omit it.
* Tool output may arrive as ``structuredContent`` (machine-readable) or as text
  content (often Markdown). Both are handled: structured content first, then a
  bounded Markdown parser for the well-known PubMed fetch layout.

Nothing is invented. If a field is absent from the tool output it is omitted, and if
the server is unreachable the source reports itself unavailable.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel, Field

from backend.evidence.models import EvidenceRecord, SourceKind

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-06-18"
DEFAULT_MCP_CONFIG = Path(__file__).resolve().parent / "mcp_servers.yaml"

_id_counter = itertools.count(1)


class McpError(RuntimeError):
    pass


class McpClient:
    """Minimal MCP client over Streamable HTTP."""

    def __init__(
        self,
        name: str,
        url: str,
        *,
        timeout_s: float = 20.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.url = url
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=6.0),
            headers={"Accept": "application/json, text/event-stream"},
        )
        self._owns_client = client is None
        self._session_id: str | None = None
        self._initialised = False
        self._lock = asyncio.Lock()
        self._available = True
        self._last_error: str | None = None
        self._tools: list[dict[str, Any]] = []

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def tools(self) -> list[dict[str, Any]]:
        return self._tools

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # -- protocol -----------------------------------------------------------
    async def _post(self, payload: dict[str, Any], *, expect_reply: bool) -> dict[str, Any] | None:
        headers: dict[str, str] = {}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        response = await self._client.post(self.url, json=payload, headers=headers)
        response.raise_for_status()
        if self._session_id is None:
            session = response.headers.get("Mcp-Session-Id") or response.headers.get("mcp-session-id")
            if session:
                self._session_id = session
        if not expect_reply:
            return None
        return self._parse_reply(response, payload.get("id"))

    @staticmethod
    def _parse_reply(response: httpx.Response, request_id: Any) -> dict[str, Any] | None:
        """Extract the message whose id matches, from JSON or an SSE stream."""

        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            messages: list[dict[str, Any]] = []
            for line in response.text.splitlines():
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if not chunk:
                    continue
                try:
                    messages.append(json.loads(chunk))
                except json.JSONDecodeError:
                    continue
            # Match strictly on the request id. Returning a different request's
            # result would be worse than returning nothing, because the caller would
            # attribute the wrong evidence to the patient.
            for message in messages:
                if message.get("id") == request_id:
                    return message
            # Only acceptable exception: a server that omits ids entirely on a
            # single-response stream.
            for message in messages:
                if "id" not in message and ("result" in message or "error" in message):
                    return message
            return None

        try:
            body = response.json()
        except ValueError:
            return None
        if isinstance(body, dict) and "id" in body:
            return body
        return body if isinstance(body, dict) else None

    async def initialize(self) -> bool:
        async with self._lock:
            if self._initialised:
                return True
            try:
                reply = await self._post(
                    {
                        "jsonrpc": "2.0",
                        "id": next(_id_counter),
                        "method": "initialize",
                        "params": {
                            "protocolVersion": PROTOCOL_VERSION,
                            "capabilities": {},
                            "clientInfo": {"name": "clinical-ambient-demo", "version": "0.1"},
                        },
                    },
                    expect_reply=True,
                )
                if not reply or "result" not in reply:
                    raise McpError(f"initialize failed: {str(reply)[:200]}")
                # Best-effort handshake completion; some servers do not require it.
                try:
                    await self._post(
                        {"jsonrpc": "2.0", "method": "notifications/initialized"},
                        expect_reply=False,
                    )
                except httpx.HTTPError:
                    pass
                self._initialised = True
                self._last_error = None
                return True
            except (httpx.HTTPError, McpError, ValueError) as error:
                self._available = False
                self._last_error = str(error)
                logger.info("MCP server %s unavailable: %s", self.name, error)
                return False

    async def list_tools(self) -> list[dict[str, Any]]:
        if not await self.initialize():
            return []
        try:
            reply = await self._post(
                {"jsonrpc": "2.0", "id": next(_id_counter), "method": "tools/list", "params": {}},
                expect_reply=True,
            )
        except httpx.HTTPError as error:
            self._available = False
            self._last_error = str(error)
            return []
        if not reply or "result" not in reply:
            return []
        self._tools = reply["result"].get("tools") or []
        return self._tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not await self.initialize():
            raise McpError(f"MCP server {self.name} is unavailable")
        reply = await self._post(
            {
                "jsonrpc": "2.0",
                "id": next(_id_counter),
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
            expect_reply=True,
        )
        if not reply:
            raise McpError(f"no reply from tool {name}")
        if "error" in reply:
            raise McpError(f"{name}: {reply['error'].get('message', reply['error'])}")
        result = reply.get("result") or {}
        if result.get("isError"):
            texts = " ".join(
                part.get("text", "") for part in result.get("content", []) if isinstance(part, dict)
            )
            raise McpError(f"{name} reported an error: {texts[:200]}")
        self._last_error = None
        return result


class ToolBinding(BaseModel):
    """Declarative mapping from a source kind to an MCP tool call."""

    server: str
    search_tool: str
    search_args: dict[str, Any] = Field(default_factory=dict)
    id_path: str = "pmids"
    fetch_tool: str | None = None
    fetch_id_arg: str = "pmids"
    fetch_args: dict[str, Any] = Field(default_factory=dict)
    result_shape: str = "markdown"
    note: str | None = None


class McpServerSpec(BaseModel):
    name: str
    url: str
    enabled: bool = True
    timeout_s: float = 20.0
    note: str | None = None


class McpConfig(BaseModel):
    version: str = "1.0"
    servers: list[McpServerSpec] = Field(default_factory=list)
    bindings: dict[str, ToolBinding] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | None = None) -> McpConfig:
        target = path or DEFAULT_MCP_CONFIG
        if not target.exists():
            return cls()
        payload = yaml.safe_load(target.read_text()) or {}
        servers = [
            McpServerSpec(name=name, **(spec or {}))
            for name, spec in (payload.get("servers") or {}).items()
        ]
        bindings = {
            kind: ToolBinding(**spec) for kind, spec in (payload.get("bindings") or {}).items() if spec
        }
        return cls(version=payload.get("version", "1.0"), servers=servers, bindings=bindings)


_PLACEHOLDER = re.compile(r"^\{(\w+)(?::[^}]*)?\}$")


def _format_args(args: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Substitute placeholders, preserving the type of the substituted value.

    A value that is *exactly* `{ids}` must stay a list, not become its string
    representation, or the target tool rejects it. A value that merely contains a
    placeholder is formatted as text.
    """

    def substitute(value: Any) -> Any:
        if isinstance(value, str):
            exact = _PLACEHOLDER.match(value)
            if exact:
                return values.get(exact.group(1))
            return value.format(**values) if "{" in value else value
        if isinstance(value, dict):
            return {key: substitute(item) for key, item in value.items()}
        if isinstance(value, list):
            return [substitute(item) for item in value]
        return value

    return {key: substitute(value) for key, value in args.items()}


def _walk_arrays(payload: Any) -> list[dict[str, Any]]:
    """Find the first list of objects anywhere in a structured payload."""

    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for value in payload.values():
            found = _walk_arrays(value)
            if found:
                return found
    return []


FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "title": ("title", "articleTitle", "name", "heading"),
    "abstract": ("abstract", "abstractText", "summary", "text", "description"),
    "authors": ("authors", "authorString", "authorList", "creators"),
    "journal": ("journal", "journalTitle", "source", "publication", "containerTitle"),
    "year": ("year", "publicationYear", "pubYear", "date"),
    "pmid": ("pmid", "pmids", "pubmedId", "pubmed_id"),
    "doi": ("doi", "dois"),
    "url": ("url", "link", "pubmedUrl"),
}


def _first(record: dict[str, Any], field: str) -> Any:
    for alias in FIELD_ALIASES[field]:
        if alias in record and record[alias] not in (None, "", []):
            return record[alias]
    return None


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [_as_text(item) for item in value]
        return ", ".join(part for part in parts if part) or None
    if isinstance(value, dict):
        for key in ("name", "string", "text", "title"):
            if key in value:
                return _as_text(value[key])
        return None
    return str(value)


def _as_year(value: Any) -> int | None:
    text = _as_text(value)
    if not text:
        return None
    match = re.search(r"(19|20)\d{2}", text)
    return int(match.group(0)) if match else None


def _first_field_segment(value: str | None) -> str | None:
    """Take the leading segment of a comma-separated field, ignoring commas inside parentheses.

    "Lancet (London, England), 402(10411), 1459-1472" -> "Lancet (London, England)"
    """

    if not value:
        return None
    depth = 0
    for index, character in enumerate(value):
        if character == "(":
            depth += 1
        elif character == ")":
            depth = max(0, depth - 1)
        elif character == "," and depth == 0:
            return value[:index].strip()
    return value.strip()


_PUBMED_BLOCK = re.compile(r"^###\s+(?P<title>.+)$", re.MULTILINE)
_FIELD = re.compile(r"^\*\*(?P<key>[A-Za-z ]+?)(?:\s*\(\d+\))?:\*\*\s*(?P<value>.*)$")
_ABSTRACT = re.compile(r"^####\s+Abstract\s*$", re.MULTILINE)


def records_from_pubmed_markdown(text: str, kind: str, query: str, server: str) -> list[EvidenceRecord]:
    """Parse the bounded Markdown layout returned by the PubMed fetch tool.

    This is extraction, not inference: every field is copied from the text the
    tool returned, and a missing field stays missing.
    """

    records: list[EvidenceRecord] = []
    starts = [match.start() for match in _PUBMED_BLOCK.finditer(text)]
    if not starts:
        return records
    starts.append(len(text))

    for index in range(len(starts) - 1):
        block = text[starts[index] : starts[index + 1]]
        heading = _PUBMED_BLOCK.search(block)
        if heading is None:
            continue
        title = heading.group("title").strip().rstrip(".")
        fields: dict[str, str] = {}
        for line in block.splitlines():
            match = _FIELD.match(line.strip())
            if match:
                fields[match.group("key").strip().lower()] = match.group("value").strip()

        abstract: str | None = None
        abstract_match = _ABSTRACT.search(block)
        if abstract_match:
            remainder = block[abstract_match.end() :]
            stop = remainder.find("####")
            abstract = (remainder[:stop] if stop != -1 else remainder).strip()

        pmid = fields.get("pmid")
        doi = fields.get("doi")
        journal = _first_field_segment(fields.get("journal"))
        year = _as_year(fields.get("article dates") or fields.get("journal"))
        authors = "\n".join(
            line.lstrip("- ").strip()
            for line in block.splitlines()
            if line.strip().startswith("- ") and "(" in line and "aff" not in line
        ) or None

        identifier = f"{server}:{pmid or doi or title[:24]}"
        records.append(
            EvidenceRecord(
                id=identifier,
                source=server,
                kind=SourceKind(kind) if kind in SourceKind._value2member_map_ else SourceKind.review,
                title=title,
                abstract=abstract,
                authors=authors,
                journal=journal,
                year=year,
                pmid=str(pmid) if pmid else None,
                doi=str(doi) if doi else None,
                url=fields.get("pubmed"),
                query=query,
            )
        )
    return records


def records_from_structured(payload: Any, kind: str, query: str, server: str) -> list[EvidenceRecord]:
    """Map a structured tool payload onto EvidenceRecords using documented aliases."""

    records: list[EvidenceRecord] = []
    for item in _walk_arrays(payload):
        title = _as_text(_first(item, "title"))
        pmid = _as_text(_first(item, "pmid"))
        doi = _as_text(_first(item, "doi"))
        if not title and not pmid and not doi:
            continue
        identifiers = [str(pmid)] if pmid else []
        identifier = f"{server}:{identifiers[0] if identifiers else (doi or title[:24])}"
        records.append(
            EvidenceRecord(
                id=identifier,
                source=server,
                kind=SourceKind(kind) if kind in SourceKind._value2member_map_ else SourceKind.review,
                title=title or (f"PMID {pmid}" if pmid else "Untitled record"),
                abstract=_as_text(_first(item, "abstract")),
                authors=_as_text(_first(item, "authors")),
                journal=_as_text(_first(item, "journal")),
                year=_as_year(_first(item, "year")),
                pmid=pmid,
                doi=doi,
                url=_as_text(_first(item, "url")),
                query=query,
            )
        )
    return records


class McpEvidenceSource:
    """An EvidenceSource backed by an MCP server, driven by declarative bindings."""

    def __init__(
        self,
        name: str,
        client: McpClient,
        bindings: dict[str, ToolBinding],
    ) -> None:
        self.name = name
        self._client = client
        self._bindings = bindings

    @property
    def kinds(self) -> frozenset[str]:
        return frozenset(self._bindings)

    @property
    def available(self) -> bool:
        return self._client.available

    @property
    def last_error(self) -> str | None:
        return self._client.last_error

    @property
    def tools(self) -> list[dict[str, Any]]:
        return self._client.tools

    async def aclose(self) -> None:
        await self._client.aclose()

    async def search(self, query: str, kind: str, limit: int) -> list[EvidenceRecord]:
        binding = self._bindings.get(kind)
        if binding is None:
            return []

        values = {"query": query, "limit": max(1, limit), "kind": kind}
        try:
            result = await self._client.call_tool(binding.search_tool, _format_args(binding.search_args, values))
        except (McpError, httpx.HTTPError) as error:
            logger.info("MCP %s/%s failed: %s", self.name, binding.search_tool, error)
            return []

        if binding.fetch_tool:
            ids = self._extract_ids(result, binding.id_path)[: max(1, limit)]
            if not ids:
                return []
            fetch_values = {**values, "ids": ids}
            fetch_args = _format_args({binding.fetch_id_arg: "{ids}", **binding.fetch_args}, fetch_values)
            try:
                result = await self._client.call_tool(binding.fetch_tool, fetch_args)
            except (McpError, httpx.HTTPError) as error:
                logger.info("MCP %s/%s failed: %s", self.name, binding.fetch_tool, error)
                return []

        return self._records(result, kind, query, binding)

    @staticmethod
    def _extract_ids(result: dict[str, Any], id_path: str) -> list[str]:
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            value = structured.get(id_path)
            if isinstance(value, list):
                return [str(item) for item in value if item not in (None, "")]
            if isinstance(value, dict):
                return [str(item) for item in value.values() if item not in (None, "")]
        # Fall back to scanning the text content for identifiers.
        text = " ".join(
            part.get("text", "") for part in result.get("content", []) if isinstance(part, dict)
        )
        match = re.search(r"\*\*PMIDs?:\*\*\s*([0-9,\s]+)", text)
        if match:
            return [token.strip() for token in match.group(1).split(",") if token.strip()]
        return []

    def _records(self, result: dict[str, Any], kind: str, query: str, binding: ToolBinding) -> list[EvidenceRecord]:
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            records = records_from_structured(structured, kind, query, self.name)
            if records:
                return records
        text = "\n".join(
            part.get("text", "") for part in result.get("content", []) if isinstance(part, dict)
        )
        if "###" in text:
            return records_from_pubmed_markdown(text, kind, query, self.name)
        return records_from_structured(text, kind, query, self.name)


def build_mcp_sources(
    config: McpConfig,
    *,
    client_factory: Any | None = None,
) -> list[McpEvidenceSource]:
    """Create one source per enabled server that has at least one binding."""

    sources: list[McpEvidenceSource] = []
    for spec in config.servers:
        if not spec.enabled:
            continue
        bindings = {
            kind: binding for kind, binding in config.bindings.items() if binding.server == spec.name
        }
        if not bindings:
            continue
        client = (
            client_factory(spec)
            if client_factory is not None
            else McpClient(spec.name, spec.url, timeout_s=spec.timeout_s)
        )
        sources.append(McpEvidenceSource(spec.name, client, bindings))
    return sources
