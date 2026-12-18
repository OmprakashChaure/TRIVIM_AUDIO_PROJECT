from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field, field_validator


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class RecordingCreate(BaseModel):
    title: str = Field(min_length=1, max_length=250)
    source_type: str = Field(default="upload", max_length=40)
    started_at: datetime | None = None

    @field_validator("started_at")
    @classmethod
    def require_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("started_at must include a timezone.")
        return value


class ProcessRequest(BaseModel):
    enable_diarization: bool = False
    language: str | None = Field(default=None, max_length=20)
    keyterms: list[str] = Field(default_factory=list, max_length=30)
    template: Literal["executive", "one_on_one", "sales", "standup", "lecture"] = "executive"


class RecordingUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=250)
    speaker_names: dict[str, str] | None = None
    notes: str | None = Field(default=None, max_length=50_000)
    template: Literal["executive", "one_on_one", "sales", "standup", "lecture"] | None = None
    action_items_done: dict[str, bool] | None = None

    @field_validator("title")
    @classmethod
    def reject_blank_title(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("title must not be blank.")
        return value


class MemoryCreate(BaseModel):
    title: str = Field(min_length=1, max_length=250)
    content: str = Field(min_length=1, max_length=30_000)
    summary: str = Field(default="", max_length=5_000)
    memory_type: str = Field(default="semantic", max_length=40)
    topics: list[str] = Field(default_factory=list, max_length=30)


class MemoryPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=250)
    content: str | None = Field(default=None, min_length=1, max_length=30_000)
    summary: str | None = Field(default=None, max_length=5_000)

    @field_validator("title", "content", "summary")
    @classmethod
    def reject_blank_values(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Field must not be blank.")
        return value


class SearchFilters(BaseModel):
    memory_type: Literal["episodic", "semantic", "task", "entity", "contextual"] | None = None
    recording_id: str | None = Field(default=None, min_length=1, max_length=36)
    transcript_id: str | None = Field(default=None, min_length=1, max_length=36)
    from_date: datetime | None = None
    to_date: datetime | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=20)
    filters: SearchFilters = Field(default_factory=SearchFilters)


class ConversationCreate(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=250)


class QuestionRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8_000)


class ConsentRequest(BaseModel):
    external_processing_consent: bool


class ProviderConfigUpdate(BaseModel):
    provider: Literal["openai", "anthropic", "google", "groq"]
    model: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9._:/-]+$")
    enabled: bool = True


class UserProviderConfigUpdate(BaseModel):
    provider: Literal["openai", "anthropic", "google", "groq"]
    model: str | None = Field(default=None, min_length=1, max_length=120, pattern=r"^[A-Za-z0-9._:/-]+$")
    api_key: str | None = Field(default=None, max_length=300)
    clear_api_key: bool = False
    enabled: bool = True


class UserSttConfigUpdate(BaseModel):
    provider: Literal["deepgram", "groq", "openai"]
    model: str | None = Field(default=None, min_length=1, max_length=120, pattern=r"^[A-Za-z0-9._:/-]+$")
    api_key: str | None = Field(default=None, max_length=300)
    clear_api_key: bool = False


class AgentRunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=8_000)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=36)


class AgentApprovalRequest(BaseModel):
    decision: Literal["approve", "reject"]


class NoteIngestRequest(BaseModel):
    title: str = Field(min_length=1, max_length=250)
    content: str = Field(min_length=1, max_length=200_000)
    source_type: Literal["note", "document", "meeting_notes"] = "note"
    template: Literal["executive", "one_on_one", "sales", "standup", "lecture"] = "executive"
    extract_memories: bool = True
    started_at: datetime | None = None

    @field_validator("title", "content")
    @classmethod
    def reject_blank_note_fields(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be blank.")
        return value

    @field_validator("started_at")
    @classmethod
    def require_note_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("started_at must include a timezone.")
        return value


class MCPServerConfig(BaseModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    url: str = Field(min_length=8, max_length=500)
    allowed_tools: list[str] = Field(default_factory=list, max_length=50)
    sensitive: bool = True
    headers: dict[str, str] = Field(default_factory=dict)


class MCPServersUpdate(BaseModel):
    servers: list[MCPServerConfig] = Field(default_factory=list, max_length=20)


class MCPServerTestRequest(BaseModel):
    url: str = Field(min_length=8, max_length=500)
    headers: dict[str, str] = Field(default_factory=dict)



