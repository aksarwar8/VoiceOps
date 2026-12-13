"""Typed inputs, results and audit metadata for the CRM."""

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Generic, Self, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
    StrictBool,
    StringConstraints,
    model_validator,
)

from voiceops.models import (
    ConsentChannel,
    ConsentDecision,
    ConsentScope,
    Contact,
    Phone,
    RecordId,
    Text,
    Timestamp,
)


def normalize_email(value: str) -> str:
    Contact.validate_email(value)
    return value.lower()


def strip_phone_formatting(value: object) -> object:
    if isinstance(value, str):
        return value.translate(str.maketrans("", "", " ()-.\t"))
    return value


def normalize_instant(value: datetime) -> datetime:
    try:
        return value.astimezone(UTC)
    except OverflowError:
        raise ValueError("timestamp is outside the supported UTC range") from None


Email = Annotated[Text, AfterValidator(normalize_email)]
ContactPhone = Annotated[Phone, BeforeValidator(strip_phone_formatting)]
Instant = Annotated[Timestamp, AfterValidator(normalize_instant)]
Option = Annotated[str, StringConstraints(min_length=1, max_length=128)]
T = TypeVar("T")


class Code(StrEnum):
    OK = "ok"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    INVALID_SESSION = "invalid_session"
    SESSION_EXISTS = "session_exists"
    UNKNOWN_BUSINESS = "unknown_business"
    VERIFICATION_REQUIRED = "verification_required"
    ACCESS_DENIED = "access_denied"
    DUPLICATE_CONTACT = "duplicate_contact"
    INVALID_CONTACT = "invalid_contact"
    CONTACT_METHOD_REQUIRED = "contact_method_required"
    PHONE_MISMATCH = "phone_mismatch"
    RECORD_CONFLICT = "record_conflict"
    MISSING_CONFIRMATION = "missing_confirmation"
    INVALID_CONFIRMATION = "invalid_confirmation"
    CONFIRMATION_EXPIRED = "confirmation_expired"
    CONFIRMATION_REUSED = "confirmation_reused"
    CONFIRMATION_MISMATCH = "confirmation_mismatch"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    TIMEZONE_REQUIRED = "timezone_required"
    INVALID_TIME = "invalid_time"
    PAST_SLOT = "past_slot"
    OUTSIDE_CALLING_HOURS = "outside_calling_hours"
    SLOT_CONFLICT = "slot_conflict"
    CONSENT_MISSING = "consent_missing"
    CONSENT_DENIED = "consent_denied"
    CONSENT_REVOKED = "consent_revoked"
    RETRY_TOO_EARLY = "retry_too_early"
    RETRY_WINDOW_MISSED = "retry_window_missed"
    RETRY_LIMIT_REACHED = "retry_limit_reached"
    ALREADY_REACHED = "already_reached"


class Operation(StrEnum):
    OPEN_SESSION = "open_session"
    CONFIRM_ACTION = "confirm_action"
    FIND_CONTACT = "find_contact"
    CREATE_CONTACT = "create_contact"
    UPDATE_CONTACT = "update_contact"
    CHECK_AVAILABILITY = "check_availability"
    SCHEDULE_CALLBACK = "schedule_callback"
    CREATE_HANDOFF = "create_handoff"
    RECORD_CONSENT = "record_consent"
    CHECK_OUTBOUND_ELIGIBILITY = "check_outbound_eligibility"
    RECORD_PHONE_ATTEMPT = "record_phone_attempt"


class CRMModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Result(CRMModel, Generic[T]):
    code: Code
    value: T | None = None
    replayed: bool = False

    @property
    def ok(self) -> bool:
        return self.code == Code.OK


class SessionBinding(CRMModel):
    """Identity and preferences supplied by the trusted application."""

    session_id: Option
    business_id: RecordId
    verified_contact_id: RecordId | None = None
    allow_new_contact: StrictBool = False
    utc_offset_minutes: Annotated[int, Field(strict=True, ge=-840, le=840)] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class SessionContext:
    """Opaque capability. Constructing a lookalike does not register it."""

    session_id: str
    business_id: str
    verified_contact_id: str | None


class FindContactRequest(CRMModel):
    contact_id: RecordId | None = None
    email: Email | None = None
    phone: ContactPhone | None = None


class CreateContactRequest(CRMModel):
    name: Text
    email: Email | None = None
    phone: ContactPhone | None = None

    @model_validator(mode="after")
    def require_contact_method(self) -> Self:
        if self.email is None and self.phone is None:
            raise ValueError("a contact requires an email or phone")
        return self


class UpdateContactRequest(CRMModel):
    contact_id: RecordId
    name: Text | None = None
    email: Email | None = None
    phone: ContactPhone | None = None

    @model_validator(mode="after")
    def require_changes(self) -> Self:
        if self.model_fields_set == {"contact_id"}:
            raise ValueError("at least one contact change is required")
        if "name" in self.model_fields_set and self.name is None:
            raise ValueError("name cannot be cleared")
        return self


class AvailabilityRequest(CRMModel):
    scheduled_for: Instant


class ScheduleCallbackRequest(AvailabilityRequest):
    contact_id: RecordId
    phone: ContactPhone


class CreateHandoffRequest(CRMModel):
    contact_id: RecordId | None = None
    reason: Text


class RecordConsentRequest(CRMModel):
    contact_id: RecordId
    channel: ConsentChannel
    scope: ConsentScope
    decision: ConsentDecision


class OutboundRequest(CRMModel):
    contact_id: RecordId
    channel: ConsentChannel
    scope: ConsentScope


class CallOutcome(StrEnum):
    ANSWERED = "answered"
    UNANSWERED = "unanswered"


class PhoneAttemptRequest(CRMModel):
    contact_id: RecordId
    scope: ConsentScope
    outcome: CallOutcome


class PhoneAttempt(CRMModel):
    business_id: RecordId
    contact_id: RecordId
    scope: ConsentScope
    outcome: CallOutcome
    occurred_at: Instant


class WriteCredentials(CRMModel):
    idempotency_key: Option
    confirmation_token: SecretStr | None = None


class Confirmation(CRMModel):
    token: SecretStr
    expires_at: Instant


class Slot(CRMModel):
    starts_at: Instant
    ends_at: Instant


class AuditEvent(CRMModel):
    occurred_at: Instant
    operation: Operation
    code: Code
    business_id: RecordId | None = None
    session_ref: RecordId | None = None
    confirmed_operation: Operation | None = None
    replayed: bool = False


WriteRequest = (
    CreateContactRequest
    | UpdateContactRequest
    | ScheduleCallbackRequest
    | CreateHandoffRequest
    | RecordConsentRequest
)
