from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ...infrastructure.database.models import Memory, Recording, Transcript, User
from ..embeddings.service import active_embedding_model_name, active_embedding_provider, build_memory_embedding_text, embed_text
from ..llm_providers.base import ProviderFailure
from .mcp_client import call_mcp_tool, load_approved_mcp_servers


class SearchMemoriesArgs(BaseModel):
    query: str = Field(default="", min_length=0, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    memory_type: Literal["episodic", "semantic", "task", "entity", "contextual"] | None = None


class SearchTranscriptsArgs(BaseModel):
    query: str = Field(default="", min_length=0, max_length=500)
    limit: int = Field(default=5, ge=1, le=10)


class ListActionItemsArgs(BaseModel):
    limit: int = Field(default=10, ge=1, le=20)


class GetRecordingTranscriptArgs(BaseModel):
    recording_id: str = Field(min_length=1, max_length=64)


class CreateMemoryArgs(BaseModel):
    title: str = Field(min_length=1, max_length=250)
    content: str = Field(min_length=1, max_length=10_000)
    memory_type: Literal["episodic", "semantic", "task", "entity", "contextual"] = "task"
    topics: list[str] = Field(default_factory=list, max_length=10)


class DeleteMemoryArgs(BaseModel):
    memory_id: str = Field(min_length=1, max_length=64)


BUILTIN_TOOLS: dict[str, dict[str, Any]] = {
    "search_memories": {
        "description": "Search the user's stored memories by query and optional memory_type.",
        "schema": SearchMemoriesArgs,
        "sensitive": False,
    },
    "search_transcripts": {
        "description": "Search across the user's meeting and voice transcripts by keyword.",
        "schema": SearchTranscriptsArgs,
        "sensitive": False,
    },
    "list_action_items": {
        "description": "List extracted action items across the user's memories and recordings.",
        "schema": ListActionItemsArgs,
        "sensitive": False,
    },
    "get_recording_transcript": {
        "description": "Fetch the full transcript and speaker segments for a specific recording_id.",
        "schema": GetRecordingTranscriptArgs,
        "sensitive": False,
    },
    "create_memory": {
        "description": "Save a new structured memory or task note to the user's library (requires approval).",
        "schema": CreateMemoryArgs,
        "sensitive": True,
    },
    "delete_memory": {
        "description": "Soft-delete a specific memory_id from the user's library (requires approval).",
        "schema": DeleteMemoryArgs,
        "sensitive": True,
    },
}


def available_tools_catalog(db: Session | None = None) -> list[dict[str, Any]]:
    catalog = [
        {
            "name": name,
            "description": spec["description"],
            "sensitive": spec["sensitive"],
            "parameters": spec["schema"].model_json_schema(),
        }
        for name, spec in BUILTIN_TOOLS.items()
    ]
    for server in load_approved_mcp_servers(db):
        for tool_name in server["allowed_tools"]:
            catalog.append(
                {
                    "name": f"mcp:{server['name']}:{tool_name}",
                    "description": f"Approved MCP tool '{tool_name}' on server '{server['name']}'.",
                    "sensitive": server["sensitive"],
                    "parameters": {"type": "object"},
                }
            )
    return catalog


def validate_tool_call(
    tool_name: str,
    raw_arguments: Any,
    db: Session | None = None,
) -> tuple[dict[str, Any], bool]:
    if not isinstance(raw_arguments, dict):
        raise ProviderFailure("TOOL_EXECUTION_FAILED", f"Tool '{tool_name}' arguments must be a JSON object.")

    if tool_name in BUILTIN_TOOLS:
        spec = BUILTIN_TOOLS[tool_name]
        try:
            validated = spec["schema"].model_validate(raw_arguments)
        except ValidationError as error:
            raise ProviderFailure("TOOL_EXECUTION_FAILED", f"Invalid inputs for tool '{tool_name}': {error}") from error
        return validated.model_dump(), bool(spec["sensitive"])

    if tool_name.startswith("mcp:"):
        parts = tool_name.split(":", 2)
        if len(parts) != 3:
            raise ProviderFailure("TOOL_EXECUTION_FAILED", f"Malformed MCP tool name '{tool_name}'.")
        _, server_name, mcp_tool = parts
        for server in load_approved_mcp_servers(db):
            if server["name"] == server_name and mcp_tool in server["allowed_tools"]:
                return raw_arguments, bool(server["sensitive"])
        raise ProviderFailure("TOOL_EXECUTION_FAILED", f"MCP tool '{tool_name}' is not allowlisted.")

    raise ProviderFailure("TOOL_EXECUTION_FAILED", f"Tool '{tool_name}' is not permitted.")


def execute_validated_tool(
    db: Session,
    user: User,
    tool_name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    if tool_name == "search_memories":
        query_text = (args.get("query") or "").strip()
        if not query_text:
            stmt = select(Memory).where(Memory.user_id == user.id)
            if args.get("memory_type"):
                stmt = stmt.where(Memory.memory_type == args["memory_type"])
            recent = list(db.scalars(stmt.order_by(Memory.created_at.desc()).limit(args["top_k"])).all())
            return {
                "retrieval_mode": "recent",
                "matches": [
                    {
                        "memory_id": mem.id,
                        "title": mem.title,
                        "summary": mem.summary,
                        "content": mem.content[:400],
                        "score": 1.0,
                    }
                    for mem in recent
                ],
            }

        from ...api.v1.endpoints.routes import _search_candidates

        results, mode = _search_candidates(
            db,
            user,
            query_text,
            args["top_k"],
            memory_type=args.get("memory_type"),
        )
        return {
            "retrieval_mode": mode,
            "matches": [
                {
                    "memory_id": mem.id,
                    "title": mem.title,
                    "summary": mem.summary,
                    "content": mem.content[:400],
                    "score": round(score, 4),
                }
                for mem, score in results
            ],
        }

    if tool_name == "search_transcripts":
        query_text = (args.get("query") or "").strip()
        stmt = (
            select(Recording, Transcript)
            .join(Transcript, Transcript.recording_id == Recording.id)
            .where(Recording.user_id == user.id)
        )
        if query_text:
            pattern = f"%{query_text}%"
            stmt = stmt.where(or_(Recording.title.ilike(pattern), Transcript.full_text.ilike(pattern)))
        rows = list(db.execute(stmt.order_by(Recording.created_at.desc()).limit(args["limit"])).all())
        return {
            "matches": [
                {
                    "recording_id": rec.id,
                    "title": rec.title,
                    "language": tr.language,
                    "snippet": tr.full_text[:400],
                }
                for rec, tr in rows
            ]
        }

    if tool_name == "list_action_items":
        memories = list(
            db.scalars(
                select(Memory)
                .where(Memory.user_id == user.id, Memory.is_deleted.is_(False))
                .order_by(Memory.created_at.desc())
                .limit(30)
            ).all()
        )
        items: list[dict[str, str]] = []
        for mem in memories:
            for action in mem.action_items or []:
                items.append({"source": mem.title, "action_item": action})
                if len(items) >= args["limit"]:
                    break
            if len(items) >= args["limit"]:
                break
        return {"action_items": items}

    if tool_name == "get_recording_transcript":
        rec = db.scalar(
            select(Recording).where(Recording.id == args["recording_id"], Recording.user_id == user.id)
        )
        if rec is None or rec.transcript is None:
            return {"error": "Transcript not found for this recording."}
        return {
            "recording_id": rec.id,
            "title": rec.title,
            "language": rec.transcript.language,
            "full_text": rec.transcript.full_text[:4000],
            "segments": (rec.transcript.segments or [])[:30],
        }

    if tool_name == "create_memory":
        memory = Memory(
            user_id=user.id,
            title=args["title"].strip(),
            content=args["content"].strip(),
            summary=args["content"].strip()[:160],
            memory_type=args["memory_type"],
            topics=args.get("topics", []),
        )
        if active_embedding_provider() != "unconfigured":
            try:
                memory.embedding = embed_text(
                    build_memory_embedding_text(
                        memory.title,
                        memory.content,
                        topics=memory.topics,
                    )
                )
                memory.embedding_model = active_embedding_model_name()
                memory.embedding_status = "indexed" if memory.embedding else "pending"
            except Exception:
                memory.embedding_status = "failed"
        db.add(memory)
        db.commit()
        db.refresh(memory)
        return {"created_memory_id": memory.id, "title": memory.title, "memory_type": memory.memory_type}

    if tool_name == "delete_memory":
        mem = db.scalar(
            select(Memory).where(
                Memory.id == args["memory_id"],
                Memory.user_id == user.id,
                Memory.is_deleted.is_(False),
            )
        )
        if mem is None:
            return {"error": "Memory not found."}
        mem.is_deleted = True
        db.commit()
        return {"deleted_memory_id": mem.id, "status": "deleted"}

    if tool_name.startswith("mcp:"):
        _, server_name, mcp_tool = tool_name.split(":", 2)
        for server in load_approved_mcp_servers(db):
            if server["name"] == server_name:
                return call_mcp_tool(server, mcp_tool, args)

    raise ProviderFailure("TOOL_EXECUTION_FAILED", f"Unsupported tool '{tool_name}'.")
