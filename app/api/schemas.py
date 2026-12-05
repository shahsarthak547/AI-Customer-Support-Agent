import re

from pydantic import BaseModel, Field, field_validator

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def _validate_optional_identifier(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    if _CONTROL_CHAR_RE.search(value):
        raise ValueError(f"{field_name} contains invalid control characters.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank when provided.")
    return cleaned


class SupportRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=100)
    owner_id: str | None = Field(default=None, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=128)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Message cannot be empty.")

        return value

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str | None) -> str | None:
        return _validate_optional_identifier(value, "conversation_id")

    @field_validator("owner_id")
    @classmethod
    def validate_owner_id(cls, value: str | None) -> str | None:
        return _validate_optional_identifier(value, "owner_id")

    @field_validator("idempotency_key")
    @classmethod
    def validate_idempotency_key(cls, value: str | None) -> str | None:
        return _validate_optional_identifier(value, "idempotency_key")


class ClassificationResponse(BaseModel):
    message: str
    intent: str
    confidence: float


class RetrievalCase(BaseModel):
    customer_text: str
    support_text: str
    similarity: float


class RetrievalResponse(BaseModel):
    message: str
    cases: list[RetrievalCase]


class SupportResponse(BaseModel):
    customer_message: str
    intent: str
    classifier_confidence: float
    top_retrieval_similarity: float | None
    decision: str
    decision_reason: str
    response: str | None


class ConversationTurnRequest(SupportRequest):
    pass


class ConversationTurnResponse(SupportResponse):
    conversation_id: str
    conversation_status: str
    turn_number: int
    awaiting_clarification: bool
    clarification_resolved: bool
    topic_changed: bool
