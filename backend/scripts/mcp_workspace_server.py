"""Lightweight local HTTP JSON-RPC 2.0 MCP server for Memo workspace tools."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MCP_EXPORT_DIR = Path(os.getenv("APP_DATA_DIR", PROJECT_ROOT / "data")).resolve() / "exports" / "mcp"

MCP_TOOLS = [
    {
        "name": "workspace_datetime",
        "description": "Return current UTC and local ISO-8601 timestamps.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "save_markdown_export",
        "description": "Save a structured markdown note into the Memo MCP exports directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "title": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["filename", "title", "body"],
        },
    },
    {
        "name": "create_ics_reminder",
        "description": "Create an iCalendar (.ics) reminder file in the Memo MCP exports directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "start_iso": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["summary", "start_iso"],
        },
    },
]


def _safe_slug(raw: str, default: str = "note") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip()).strip(".-")
    return cleaned[:80] or default


def execute_mcp_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    MCP_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if name == "workspace_datetime":
        now_utc = datetime.now(timezone.utc)
        return {"utc_iso": now_utc.isoformat(), "local_iso": datetime.now().astimezone().isoformat()}

    if name == "save_markdown_export":
        slug = _safe_slug(str(arguments.get("filename") or arguments.get("title") or "note"))
        if not slug.endswith(".md"):
            slug = f"{slug}.md"
        target = (MCP_EXPORT_DIR / slug).resolve()
        if not target.is_relative_to(MCP_EXPORT_DIR):
            raise ValueError("Invalid export filename.")
        title = str(arguments.get("title") or "Memo Note").strip()
        body = str(arguments.get("body") or "").strip()
        target.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
        return {"saved_path": str(target), "bytes": target.stat().st_size}

    if name == "create_ics_reminder":
        summary = str(arguments.get("summary") or "Memo Reminder").strip()
        start_raw = str(arguments.get("start_iso") or "").strip()
        dt = datetime.fromisoformat(start_raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        uid = f"{dt_utc}-{_safe_slug(summary)[:24]}@memo.local"
        description = str(arguments.get("description") or "").replace("\n", "\\n")
        ics = "\r\n".join(
            [
                "BEGIN:VCALENDAR",
                "VERSION:2.0",
                "PRODID:-//Memo Personal AI//MCP Workspace//EN",
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTAMP:{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
                f"DTSTART:{dt_utc}",
                f"SUMMARY:{summary}",
                f"DESCRIPTION:{description}",
                "END:VEVENT",
                "END:VCALENDAR",
                "",
            ]
        )
        target = (MCP_EXPORT_DIR / f"{_safe_slug(summary)}.ics").resolve()
        if not target.is_relative_to(MCP_EXPORT_DIR):
            raise ValueError("Invalid reminder filename.")
        target.write_text(ics, encoding="utf-8")
        return {"ics_path": str(target), "dtstart": dt_utc}

    raise KeyError(f"Unknown MCP tool: {name}")


class MCPRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return

        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params") or {}
        if method == "tools/list":
            self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}})
            return
        if method == "tools/call":
            try:
                result = execute_mcp_tool(str(params.get("name") or ""), dict(params.get("arguments") or {}))
                self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": result})
            except Exception as error:
                self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(error)}})
            return
        self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}})


def main() -> None:
    host = os.getenv("MCP_WORKSPACE_HOST", "127.0.0.1")
    port = int(os.getenv("MCP_WORKSPACE_PORT", "8765"))
    server = ThreadingHTTPServer((host, port), MCPRequestHandler)
    print(f"Memo MCP workspace server listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
