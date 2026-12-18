import json
import logging
from typing import Any

import httpx
from sqlalchemy.orm import Session

from ...core.config import MCP_SERVERS_JSON
from ...infrastructure.database.models import SystemSetting
from ..llm_providers.base import ProviderFailure

logger = logging.getLogger(__name__)


def _normalize_server_entry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    name = entry.get("name")
    url = entry.get("url")
    if not isinstance(name, str) or not name.strip():
        return None
    if not isinstance(url, str) or not url.strip().startswith(("https://", "http://127.0.0.1", "http://localhost")):
        return None
    raw_headers = entry.get("headers") if isinstance(entry.get("headers"), dict) else {}
    headers = {
        str(k).strip(): str(v)
        for k, v in raw_headers.items()
        if isinstance(k, str) and k.strip() and isinstance(v, str)
    }
    return {
        "name": name.strip(),
        "url": url.strip(),
        "allowed_tools": [
            str(t).strip()
            for t in (entry.get("allowed_tools") or [])
            if isinstance(t, str) and t.strip()
        ],
        "sensitive": bool(entry.get("sensitive", True)),
        "headers": headers,
    }


def load_approved_mcp_servers(db: Session | None = None) -> list[dict[str, Any]]:
    """Load approved MCP servers from SystemSetting('mcp_servers') and MCP_SERVERS_JSON."""
    servers_by_name: dict[str, dict[str, Any]] = {}
    if MCP_SERVERS_JSON.strip():
        try:
            parsed = json.loads(MCP_SERVERS_JSON)
            if isinstance(parsed, list):
                for entry in parsed:
                    normalized = _normalize_server_entry(entry)
                    if normalized:
                        servers_by_name[normalized["name"]] = normalized
        except json.JSONDecodeError:
            logger.warning("Invalid MCP_SERVERS_JSON; ignoring env MCP configuration.")

    if db is not None:
        setting = db.get(SystemSetting, "mcp_servers")
        if setting and isinstance(setting.value, dict):
            entries = setting.value.get("servers")
            if isinstance(entries, list):
                for entry in entries:
                    normalized = _normalize_server_entry(entry)
                    if normalized:
                        servers_by_name[normalized["name"]] = normalized

    return list(servers_by_name.values())


def redact_mcp_servers(servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return MCP server configurations with header secret values redacted."""
    return [
        {
            "name": server["name"],
            "url": server["url"],
            "allowed_tools": server["allowed_tools"],
            "sensitive": server["sensitive"],
            "header_keys": sorted((server.get("headers") or {}).keys()),
        }
        for server in servers
    ]


def discover_mcp_tools(url: str, headers: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Query an MCP HTTP JSON-RPC server with tools/list and return discovered tool metadata."""
    if not url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        raise ProviderFailure("TOOL_EXECUTION_FAILED", "MCP server URL must use https:// or localhost.")
    payload = {"jsonrpc": "2.0", "id": "memo-mcp-list", "method": "tools/list", "params": {}}
    try:
        with httpx.Client(timeout=httpx.Timeout(10.0, connect=5.0)) as client:
            response = client.post(url, json=payload, headers=headers or {})
    except (httpx.TimeoutException, httpx.RequestError) as error:
        raise ProviderFailure("TOOL_EXECUTION_FAILED", f"MCP server '{url}' could not be reached.") from error
    if not response.is_success:
        raise ProviderFailure("TOOL_EXECUTION_FAILED", f"MCP server returned HTTP {response.status_code}.")
    try:
        data = response.json()
    except ValueError as error:
        raise ProviderFailure("TOOL_EXECUTION_FAILED", "MCP server returned invalid JSON.") from error
    if not isinstance(data, dict) or "error" in data:
        raise ProviderFailure("TOOL_EXECUTION_FAILED", "MCP server tools/list returned an error.")
    result = data.get("result")
    tools = result.get("tools") if isinstance(result, dict) else result
    if not isinstance(tools, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in tools:
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip():
            cleaned.append(
                {
                    "name": item["name"].strip(),
                    "description": str(item.get("description") or ""),
                    "inputSchema": item.get("inputSchema") if isinstance(item.get("inputSchema"), dict) else {"type": "object"},
                }
            )
    return cleaned


def call_mcp_tool(server: dict[str, Any], tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute an allowlisted tool on a configured HTTP JSON-RPC MCP server."""
    if tool_name not in server.get("allowed_tools", []):
        raise ProviderFailure("TOOL_EXECUTION_FAILED", f"MCP tool '{tool_name}' is not in the server allowlist.")
    payload = {
        "jsonrpc": "2.0",
        "id": "memo-mcp-1",
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    try:
        with httpx.Client(timeout=httpx.Timeout(20.0, connect=5.0)) as client:
            response = client.post(server["url"], json=payload, headers=server.get("headers") or {})
    except (httpx.TimeoutException, httpx.RequestError) as error:
        raise ProviderFailure("TOOL_EXECUTION_FAILED", f"MCP server '{server['name']}' could not be reached.") from error
    if not response.is_success:
        raise ProviderFailure("TOOL_EXECUTION_FAILED", f"MCP server returned HTTP {response.status_code}.")
    try:
        data = response.json()
    except ValueError as error:
        raise ProviderFailure("TOOL_EXECUTION_FAILED", "MCP server returned invalid JSON.") from error
    if not isinstance(data, dict) or "error" in data:
        raise ProviderFailure("TOOL_EXECUTION_FAILED", "MCP tool execution returned an error.")
    result = data.get("result")
    if not isinstance(result, (dict, list, str)):
        raise ProviderFailure("TOOL_EXECUTION_FAILED", "MCP tool returned an unsupported result format.")
    return {"mcp_server": server["name"], "tool": tool_name, "output": result}
