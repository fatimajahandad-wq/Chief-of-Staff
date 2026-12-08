"""Pydantic v2 models: API input/output, Router structured output, and tool argument schemas."""
from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Intent = Literal["schedule", "expense", "needs_reply", "noise", "human_escalation"]


# ---------- Router (Supervisor) structured output ----------
class RouteDecision(BaseModel):
    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(description="One-sentence explanation of why this route was chosen.")


# ---------- Tool argument schemas (least-privilege, validated) ----------
class AvailabilitySchema(BaseModel):
    date: str = Field(description="Date to check, format YYYY-MM-DD.")

    @field_validator("date")
    @classmethod
    def valid_date(cls, v: str) -> str:
        date.fromisoformat(v)
        return v


class CalendarEventSchema(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    date: str = Field(description="Event date, format YYYY-MM-DD.")
    start_time: str = Field(description="24-hour start time, format HH:MM.")
    duration_mins: int = Field(description="Duration in minutes, must be > 0.")

    @field_validator("duration_mins")
    @classmethod
    def positive_duration(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("duration_mins must be greater than 0")
        if v > 24 * 60:
            raise ValueError("duration_mins cannot exceed 24 hours")
        return v

    @field_validator("date")
    @classmethod
    def valid_date(cls, v: str) -> str:
        date.fromisoformat(v)
        return v

    @field_validator("start_time")
    @classmethod
    def valid_time(cls, v: str) -> str:
        datetime.strptime(v, "%H:%M")
        return v


class ExpenseSchema(BaseModel):
    vendor: str = Field(min_length=1, max_length=120)
    amount: float = Field(description="Amount due/charged, must be > 0.")
    currency: str = Field(description="ISO currency code, e.g. PKR, USD.", min_length=3, max_length=3)
    due_date: str = Field(description="Due or charge date, format YYYY-MM-DD.")
    category: Literal["utilities", "subscription", "travel", "food", "other"]

    @field_validator("amount")
    @classmethod
    def positive_amount(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("amount must be greater than 0")
        return v

    @field_validator("currency")
    @classmethod
    def upper_currency(cls, v: str) -> str:
        return v.upper()

    @field_validator("due_date")
    @classmethod
    def valid_date(cls, v: str) -> str:
        date.fromisoformat(v)
        return v


class EmailDraftSchema(BaseModel):
    recipient: str = Field(min_length=3, max_length=254)
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=4000)


# ---------- API models ----------
class TriageRequest(BaseModel):
    sender: str = Field(min_length=1, max_length=254, examples=["billing@ptcl.com"])
    subject: str = Field(default="", max_length=500, examples=["November Internet Bill"])
    body: str = Field(min_length=1, max_length=20000, examples=["Amount due: 4500 PKR by Nov 28."])
    # NOTE: the 2,000-char business limit is enforced by the input guardrail (HTTP 400),
    # not here (which would be HTTP 422), so blocked attempts get logged consistently.


class Observability(BaseModel):
    latency_ms: int
    slo_target_ms: int
    slo_met: bool
    router_model: str
    worker_model: str
    input_tokens: int
    output_tokens: int
    worker_input_tokens: int
    worker_output_tokens: int
    estimated_cost_usd: float


class TriageResponse(BaseModel):
    trace_id: str
    intent: Intent
    confidence: Optional[float]
    reasoning: Optional[str] = None
    route_taken: list[str]
    action_summary: str
    draft_id: Optional[str] = None
    observability: Observability


class ApproveRequest(BaseModel):
    approved: bool


class ApproveResponse(BaseModel):
    draft_id: str
    status: Literal["approved_and_sent", "rejected"]
    message: str
