"""Session-scoped CRM operations and the trusted application boundary."""

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime, time, timedelta, timezone
from secrets import token_urlsafe
from typing import TypeVar, cast
from uuid import uuid4

from pydantic import ValidationError

from voiceops.crm_repository import CRMRecord, InMemoryCRMRepository, _Approval, _Session, _Write
from voiceops.crm_types import (
    AuditEvent,
    AvailabilityRequest,
    CallOutcome,
    Code,
    Confirmation,
    CreateContactRequest,
    CreateHandoffRequest,
    FindContactRequest,
    Operation,
    OutboundRequest,
    PhoneAttempt,
    PhoneAttemptRequest,
    RecordConsentRequest,
    Result,
    ScheduleCallbackRequest,
    SessionBinding,
    SessionContext,
    Slot,
    UpdateContactRequest,
    WriteCredentials,
    WriteRequest,
)
from voiceops.models import (
    Callback,
    CallbackStatus,
    Consent,
    ConsentChannel,
    ConsentDecision,
    Contact,
    Handoff,
    HandoffStatus,
)

_OPERATIONS = {
    CreateContactRequest: Operation.CREATE_CONTACT,
    UpdateContactRequest: Operation.UPDATE_CONTACT,
    ScheduleCallbackRequest: Operation.SCHEDULE_CALLBACK,
    CreateHandoffRequest: Operation.CREATE_HANDOFF,
    RecordConsentRequest: Operation.RECORD_CONSENT,
    PhoneAttemptRequest: Operation.RECORD_PHONE_ATTEMPT,
}
_CONFIRMATION_TTL = timedelta(minutes=5)
_SLOT_LENGTH = timedelta(minutes=30)
_OPEN = time(9)
_CLOSE = time(17)
T = TypeVar("T")
Written = TypeVar("Written", bound=CRMRecord | PhoneAttempt)
ActionRequest = WriteRequest | PhoneAttemptRequest
Action = TypeVar("Action", bound=ActionRequest)


class _Rejected(Exception):
    def __init__(self, code: Code) -> None:
        self.code = code


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _fingerprint(request: ActionRequest) -> str:
    arguments = request.model_dump(
        mode="json", exclude_unset=isinstance(request, UpdateContactRequest)
    )
    return _digest(json.dumps([_OPERATIONS[type(request)], arguments], sort_keys=True))


def _local_time(instant: datetime, binding: SessionBinding) -> datetime:
    if binding.utc_offset_minutes is None:
        raise _Rejected(Code.TIMEZONE_REQUIRED)
    try:
        return instant.astimezone(timezone(timedelta(minutes=binding.utc_offset_minutes)))
    except OverflowError:
        raise _Rejected(Code.INVALID_TIME) from None


def _calling_hours(local: datetime) -> bool:
    return local.weekday() < 5 and _OPEN <= local.time() < _CLOSE


def _id(kind: str) -> str:
    return f"{kind}-{uuid4().hex}"


class CRMService:
    """Operations for an application adapter to invoke with its bound context."""

    def __init__(
        self,
        repository: InMemoryCRMRepository,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._repo = repository
        self._clock = clock

    def _now(self) -> datetime:
        now = self._clock()
        if now.utcoffset() is None:
            raise ValueError("CRM clock must return a timezone-aware datetime")
        return now.astimezone(UTC)

    def _run(
        self,
        session: SessionContext,
        operation: Operation,
        execute: Callable[[SessionBinding, datetime], tuple[T, bool]],
        *,
        confirmed_operation: Operation | None = None,
    ) -> Result[T]:
        with self._repo._lock:
            now = self._now()
            principal = self._repo._sessions.get(session)
            try:
                if principal is None:
                    raise _Rejected(Code.INVALID_SESSION)
                value, replayed = execute(principal.binding, now)
                result = Result(code=Code.OK, value=value, replayed=replayed)
            except _Rejected as rejected:
                result = Result(code=rejected.code)
            self._audit(now, operation, result, principal, confirmed_operation)
            return result.model_copy(deep=True)

    def _audit(
        self,
        now: datetime,
        operation: Operation,
        result: Result,
        principal: _Session | None,
        confirmed_operation: Operation | None = None,
    ) -> None:
        self._repo._audit.append(
            AuditEvent(
                occurred_at=now,
                operation=operation,
                code=result.code,
                business_id=principal.binding.business_id if principal else None,
                session_ref=principal.audit_ref if principal else None,
                confirmed_operation=confirmed_operation,
                replayed=result.replayed,
            )
        )

    def _own_contact(self, binding: SessionBinding, contact_id: str | None) -> Contact:
        verified = binding.verified_contact_id
        if verified is None:
            raise _Rejected(Code.VERIFICATION_REQUIRED)
        if contact_id is not None and contact_id != verified:
            raise _Rejected(Code.ACCESS_DENIED)
        record = self._repo._contact(binding.business_id, verified)
        if record is None:
            raise _Rejected(Code.ACCESS_DENIED)
        return record

    def find_contact(
        self, session: SessionContext, request: FindContactRequest
    ) -> Result[Contact]:
        def execute(binding: SessionBinding, _now: datetime) -> tuple[Contact, bool]:
            contact = self._own_contact(binding, request.contact_id)
            if request.email is not None and request.email != (contact.email or "").lower():
                raise _Rejected(Code.ACCESS_DENIED)
            if request.phone is not None and request.phone != contact.phone:
                raise _Rejected(Code.ACCESS_DENIED)
            return contact, False

        return self._run(session, Operation.FIND_CONTACT, execute)

    def check_availability(
        self, session: SessionContext, request: AvailabilityRequest
    ) -> Result[Slot]:
        return self._run(
            session,
            Operation.CHECK_AVAILABILITY,
            lambda binding, now: (self._available_slot(binding, now, request.scheduled_for), False),
        )

    def create_contact(
        self, session: SessionContext, request: CreateContactRequest, credentials: WriteCredentials,
        *, expired: Callable[[], bool] | None = None,
    ) -> Result[Contact]:
        return self._write(session, request, credentials, self._create_contact, expired=expired)

    def update_contact(
        self, session: SessionContext, request: UpdateContactRequest, credentials: WriteCredentials,
        *, expired: Callable[[], bool] | None = None,
    ) -> Result[Contact]:
        return self._write(session, request, credentials, self._update_contact, expired=expired)

    def schedule_callback(
        self, session: SessionContext, request: ScheduleCallbackRequest, credentials: WriteCredentials,
        *, expired: Callable[[], bool] | None = None,
    ) -> Result[Callback]:
        return self._write(session, request, credentials, self._schedule_callback, expired=expired)

    def create_handoff(
        self, session: SessionContext, request: CreateHandoffRequest, credentials: WriteCredentials,
        *, expired: Callable[[], bool] | None = None,
    ) -> Result[Handoff]:
        return self._write(session, request, credentials, self._create_handoff, expired=expired)

    def record_consent(
        self, session: SessionContext, request: RecordConsentRequest, credentials: WriteCredentials,
        *, expired: Callable[[], bool] | None = None,
    ) -> Result[Consent]:
        return self._write(session, request, credentials, self._record_consent, expired=expired)

    def check_outbound_eligibility(
        self, session: SessionContext, request: OutboundRequest
    ) -> Result[bool]:
        def execute(binding: SessionBinding, now: datetime) -> tuple[bool, bool]:
            self._require_outbound_eligibility(binding, now, request)
            return True, False

        return self._run(session, Operation.CHECK_OUTBOUND_ELIGIBILITY, execute)

    def _authorize_action(self, binding: SessionBinding, request: ActionRequest) -> None:
        if isinstance(request, CreateContactRequest):
            if binding.verified_contact_id is not None or not binding.allow_new_contact:
                raise _Rejected(Code.ACCESS_DENIED)
        elif request.contact_id is not None:
            self._own_contact(binding, request.contact_id)

    def _require_confirmation(
        self, binding: SessionBinding, now: datetime, request: ActionRequest,
        credentials: WriteCredentials,
    ) -> _Approval:
        if credentials.confirmation_token is None:
            raise _Rejected(Code.MISSING_CONFIRMATION)
        key = _digest(credentials.confirmation_token.get_secret_value())
        approval = self._repo._approvals.get(key)
        if approval is None:
            raise _Rejected(Code.INVALID_CONFIRMATION)
        if approval.session_id != binding.session_id:
            raise _Rejected(Code.CONFIRMATION_MISMATCH)
        if approval.used:
            raise _Rejected(Code.CONFIRMATION_REUSED)
        if approval.expires_at <= now:
            raise _Rejected(Code.CONFIRMATION_EXPIRED)
        if approval.fingerprint != self._approval_fingerprint(binding, request):
            raise _Rejected(Code.CONFIRMATION_MISMATCH)
        return approval

    def _approval_fingerprint(self, binding: SessionBinding, request: ActionRequest) -> str:
        fingerprint = _fingerprint(request)
        if not isinstance(request, RecordConsentRequest) or request.decision != ConsentDecision.GRANTED:
            return fingerprint

        contact = self._own_contact(binding, request.contact_id)
        method = contact.phone
        if request.channel == ConsentChannel.EMAIL:
            method = (contact.email or "").lower()
        if not method:
            raise _Rejected(Code.CONTACT_METHOD_REQUIRED)
        # A destination change or later decision makes an earlier grant approval stale.
        latest_event = next(
            (
                consent.id for consent in reversed(self._repo._data.consents)
                if consent.business_id == binding.business_id
                and consent.contact_id == contact.id
                and consent.channel == request.channel
                and consent.scope == request.scope
            ),
            None,
        )
        return _digest(json.dumps([fingerprint, method, latest_event]))

    def _write(
        self,
        session: SessionContext,
        request: Action,
        credentials: WriteCredentials,
        apply: Callable[[SessionBinding, datetime, Action], Written],
        *,
        expired: Callable[[], bool] | None = None,
    ) -> Result[Written]:
        fingerprint = _fingerprint(request)

        def execute(binding: SessionBinding, now: datetime) -> tuple[Written, bool]:
            self._authorize_action(binding, request)
            scope = (binding.session_id, _digest(credentials.idempotency_key))
            previous = self._repo._writes.get(scope)
            if previous is not None:
                if previous.fingerprint != fingerprint:
                    raise _Rejected(Code.IDEMPOTENCY_CONFLICT)
                if previous.record is not None:
                    return cast(Written, previous.record), True

            def check_deadline() -> None:
                if expired is not None and expired():
                    raise _Rejected(Code.DEADLINE_EXCEEDED)

            check_deadline()

            approval = None
            if isinstance(request, RecordConsentRequest):
                needs_confirmation = request.decision == ConsentDecision.GRANTED
            else:
                needs_confirmation = not isinstance(request, PhoneAttemptRequest)
            if needs_confirmation:
                approval = self._require_confirmation(binding, now, request, credentials)

            def before_commit() -> None:
                # The repository lock still protects the binding and all policy state.
                if expired is not None:
                    self._authorize_action(binding, request)
                    commit_time = self._now()
                    if approval is not None:
                        self._require_confirmation(binding, commit_time, request, credentials)
                    if isinstance(request, ScheduleCallbackRequest):
                        self._available_slot(binding, commit_time, request.scheduled_for)
                check_deadline()

            entry = self._repo._writes.setdefault(scope, _Write(fingerprint))
            record = apply(binding, now, request)
            if isinstance(record, PhoneAttempt):
                before_commit()
                self._repo._attempts.append(record)
            else:
                previous_contact = (
                    self._own_contact(binding, request.contact_id)
                    if isinstance(request, UpdateContactRequest)
                    else None
                )
                try:
                    self._repo._put(
                        record, replace=isinstance(request, UpdateContactRequest), before_commit=before_commit,
                    )
                except ValidationError:
                    raise _Rejected(Code.RECORD_CONFLICT) from None
                if isinstance(record, Contact) and previous_contact is not None:
                    self._invalidate_changed_channels(previous_contact, record)
            entry.record = record
            if approval is not None:
                approval.used = True
            return record, False

        return self._run(session, _OPERATIONS[type(request)], execute)

    def _invalidate_changed_channels(self, previous: Contact, current: Contact) -> None:
        methods = (
            (ConsentChannel.PHONE, previous.phone, current.phone),
            (ConsentChannel.EMAIL, (previous.email or "").lower(), (current.email or "").lower()),
        )
        for channel, before, after in methods:
            if before != after:
                key = (current.business_id, current.id, channel)
                self._repo._consent_floor[key] = len(self._repo._data.consents)

    def _create_contact(
        self, binding: SessionBinding, now: datetime, request: CreateContactRequest
    ) -> Contact:
        contact = Contact(
            id=_id("contact"), business_id=binding.business_id, created_at=now, **request.model_dump()
        )
        if self._repo._duplicate_contact(contact):
            raise _Rejected(Code.DUPLICATE_CONTACT)
        return contact

    def _update_contact(
        self, binding: SessionBinding, _now: datetime, request: UpdateContactRequest
    ) -> Contact:
        current = self._own_contact(binding, request.contact_id)
        changes = request.model_dump(exclude={"contact_id"}, exclude_unset=True)
        try:
            contact = Contact.model_validate({**current.model_dump(), **changes})
        except ValidationError:
            raise _Rejected(Code.INVALID_CONTACT) from None
        if contact.phone is None and any(
            callback.contact_id == contact.id for callback in self._repo._data.callbacks
        ):
            raise _Rejected(Code.CONTACT_METHOD_REQUIRED)
        if self._repo._duplicate_contact(contact):
            raise _Rejected(Code.DUPLICATE_CONTACT)
        return contact

    def _available_slot(
        self, binding: SessionBinding, now: datetime, scheduled_for: datetime
    ) -> Slot:
        if scheduled_for <= now:
            raise _Rejected(Code.PAST_SLOT)
        local_start = _local_time(scheduled_for, binding)
        if not _calling_hours(local_start) or local_start.time() > time(16, 30):
            raise _Rejected(Code.OUTSIDE_CALLING_HOURS)
        try:
            ends_at = scheduled_for + _SLOT_LENGTH
        except OverflowError:
            raise _Rejected(Code.INVALID_TIME) from None
        for callback in self._repo._data.callbacks:
            if (
                callback.business_id != binding.business_id
                or callback.status != CallbackStatus.SCHEDULED
            ):
                continue
            if abs(callback.scheduled_for - scheduled_for) < _SLOT_LENGTH:
                raise _Rejected(Code.SLOT_CONFLICT)
        return Slot(starts_at=scheduled_for, ends_at=ends_at)

    def _schedule_callback(
        self, binding: SessionBinding, now: datetime, request: ScheduleCallbackRequest
    ) -> Callback:
        contact = self._own_contact(binding, request.contact_id)
        if request.phone != contact.phone:
            raise _Rejected(Code.PHONE_MISMATCH)
        slot = self._available_slot(binding, now, request.scheduled_for)
        return Callback(
            id=_id("callback"), business_id=binding.business_id, contact_id=contact.id,
            created_at=now, scheduled_for=slot.starts_at, status=CallbackStatus.SCHEDULED,
        )

    def _create_handoff(
        self, binding: SessionBinding, now: datetime, request: CreateHandoffRequest
    ) -> Handoff:
        return Handoff(
            id=_id("handoff"), business_id=binding.business_id, created_at=now,
            status=HandoffStatus.OPEN, **request.model_dump(),
        )

    def _record_consent(
        self, binding: SessionBinding, now: datetime, request: RecordConsentRequest
    ) -> Consent:
        return Consent(
            id=_id("consent"), business_id=binding.business_id, created_at=now,
            source="verified caller session", **request.model_dump(),
        )

    def _require_outbound_eligibility(
        self, binding: SessionBinding, now: datetime, request: OutboundRequest
    ) -> None:
        contact = self._own_contact(binding, request.contact_id)
        decision = None
        latest = None
        cutoff = self._repo._consent_floor.get((binding.business_id, contact.id, request.channel), 0)
        for consent in self._repo._data.consents[cutoff:]:
            if (
                consent.business_id == binding.business_id
                and consent.contact_id == contact.id
                and consent.channel == request.channel
                and consent.scope == request.scope
                and consent.created_at <= now
                and (latest is None or consent.created_at >= latest)
            ):
                decision, latest = consent.decision, consent.created_at
        if decision != ConsentDecision.GRANTED:
            raise _Rejected({
                None: Code.CONSENT_MISSING,
                ConsentDecision.DENIED: Code.CONSENT_DENIED,
                ConsentDecision.REVOKED: Code.CONSENT_REVOKED,
            }[decision])

        if request.channel == ConsentChannel.EMAIL:
            if contact.email is None:
                raise _Rejected(Code.CONTACT_METHOD_REQUIRED)
            return
        if contact.phone is None:
            raise _Rejected(Code.CONTACT_METHOD_REQUIRED)
        local = _local_time(now, binding)
        if not _calling_hours(local):
            raise _Rejected(Code.OUTSIDE_CALLING_HOURS)
        attempts = [
            attempt for attempt in self._repo._attempts
            if attempt.business_id == binding.business_id
            and attempt.contact_id == contact.id
            and attempt.scope == request.scope
        ]
        if any(attempt.outcome == CallOutcome.ANSWERED for attempt in attempts):
            raise _Rejected(Code.ALREADY_REACHED)
        if len(attempts) >= 2:
            raise _Rejected(Code.RETRY_LIMIT_REACHED)
        if attempts:
            first = _local_time(attempts[0].occurred_at, binding)
            retry_after_days = 3 if first.weekday() == 4 else 1
            days_elapsed = (local.date() - first.date()).days
            if days_elapsed < retry_after_days:
                raise _Rejected(Code.RETRY_TOO_EARLY)
            if days_elapsed > retry_after_days:
                raise _Rejected(Code.RETRY_WINDOW_MISSED)


class TrustedCRM:
    """Application-only entry points. Keep these out of an agent's tool registry."""

    def __init__(self, service: CRMService) -> None:
        self._service = service
        self._repo = service._repo

    def open_session(self, binding: SessionBinding) -> Result[SessionContext]:
        with self._repo._lock:
            now = self._service._now()
            principal = None
            if binding.session_id in self._repo._session_ids:
                result = Result(code=Code.SESSION_EXISTS)
            elif not any(business.id == binding.business_id for business in self._repo._data.businesses):
                result = Result(code=Code.UNKNOWN_BUSINESS)
            elif binding.verified_contact_id is not None and self._repo._contact(
                binding.business_id, binding.verified_contact_id
            ) is None:
                result = Result(code=Code.ACCESS_DENIED)
            else:
                context = SessionContext(
                    binding.session_id, binding.business_id, binding.verified_contact_id
                )
                principal = _Session(binding.model_copy(deep=True), _id("session"))
                self._repo._sessions[context] = principal
                self._repo._session_ids.add(binding.session_id)
                result = Result(code=Code.OK, value=context)
            self._service._audit(now, Operation.OPEN_SESSION, result, principal)
            return result

    def preview_action(
        self, session: SessionContext, request: WriteRequest
    ) -> Result[tuple[str, str | None]]:
        """Authorize a readback and bind it to the current consent destination, if applicable."""
        with self._repo._lock:
            principal = self._repo._sessions.get(session)
            if principal is None:
                return Result(code=Code.INVALID_SESSION)
            binding = principal.binding
            try:
                self._service._authorize_action(binding, request)
                fingerprint = self._service._approval_fingerprint(binding, request)
                destination = None
                if isinstance(request, RecordConsentRequest) and request.decision == ConsentDecision.GRANTED:
                    contact = self._service._own_contact(binding, request.contact_id)
                    destination = contact.phone if request.channel == ConsentChannel.PHONE else contact.email
                return Result(code=Code.OK, value=(fingerprint, destination))
            except _Rejected as rejected:
                return Result(code=rejected.code)

    def confirm_action(
        self, session: SessionContext, request: WriteRequest, *, expected_fingerprint: str | None = None,
        expired: Callable[[], bool] | None = None,
    ) -> Result[Confirmation]:
        """Issue proof after the application has obtained explicit caller approval."""
        operation = _OPERATIONS[type(request)]

        def execute(binding: SessionBinding, now: datetime) -> tuple[Confirmation, bool]:
            if expired is not None and expired():
                raise _Rejected(Code.DEADLINE_EXCEEDED)
            self._service._authorize_action(binding, request)
            fingerprint = self._service._approval_fingerprint(binding, request)
            if expected_fingerprint is not None and fingerprint != expected_fingerprint:
                raise _Rejected(Code.CONFIRMATION_MISMATCH)
            token = token_urlsafe(32)
            try:
                expires_at = now + _CONFIRMATION_TTL
            except OverflowError:
                raise _Rejected(Code.INVALID_TIME) from None
            self._repo._approvals[_digest(token)] = _Approval(
                binding.session_id, fingerprint, expires_at
            )
            return Confirmation(token=token, expires_at=expires_at), False

        return self._service._run(
            session, Operation.CONFIRM_ACTION, execute, confirmed_operation=operation
        )

    def record_phone_attempt(
        self, session: SessionContext, request: PhoneAttemptRequest, credentials: WriteCredentials
    ) -> Result[PhoneAttempt]:
        """Record a trusted report of a phone attempt without placing a call."""
        def apply(binding: SessionBinding, now: datetime, action: PhoneAttemptRequest) -> PhoneAttempt:
            self._service._require_outbound_eligibility(
                binding,
                now,
                OutboundRequest(
                    contact_id=action.contact_id, scope=action.scope, channel=ConsentChannel.PHONE
                ),
            )
            return PhoneAttempt(
                business_id=binding.business_id, occurred_at=now, **action.model_dump()
            )

        return self._service._write(session, request, credentials, apply)
