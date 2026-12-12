from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from importlib.resources import as_file, files
from threading import Barrier

import pytest
from pydantic import ValidationError

from voiceops.crm import CRMService, TrustedCRM
from voiceops.crm_repository import InMemoryCRMRepository
from voiceops.crm_types import (
    AvailabilityRequest,
    Code,
    CreateContactRequest,
    CreateHandoffRequest,
    FindContactRequest,
    Operation,
    OutboundRequest,
    PhoneAttemptRequest,
    RecordConsentRequest,
    ScheduleCallbackRequest,
    SessionBinding,
    SessionContext,
    UpdateContactRequest,
    WriteCredentials,
)
from voiceops.dataset import Dataset, load_dataset

BUSINESS = "business-lantern-ridge"
SECOND = "business-second"
PHONE = "+12025550101"
CALLBACK = OutboundRequest(contact_id="contact-001", channel="phone", scope="callback")


@dataclass
class Clock:
    now: datetime = datetime.fromisoformat("2026-01-06T15:00:00Z")

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def dataset():
    with as_file(files("voiceops").joinpath("data", "rooftop_solar.json")) as path:
        source = load_dataset(path).model_dump()
    business = source["businesses"][0]
    contact = source["contacts"][0]
    source["businesses"] += ({**business, "id": SECOND},)
    source["contacts"] += ({**contact, "id": "contact-second", "business_id": SECOND},)
    return Dataset.model_validate(source)


@pytest.fixture
def crm(dataset):
    repo = InMemoryCRMRepository(dataset)
    clock = Clock()
    service = CRMService(repo, clock=clock)
    return repo, service, TrustedCRM(service), clock


def open_session(trusted, session_id="verified", contact_id="contact-001", **kwargs):
    options = {"business_id": BUSINESS, "utc_offset_minutes": -300, **kwargs}
    result = trusted.open_session(
        SessionBinding(session_id=session_id, verified_contact_id=contact_id, **options)
    )
    assert result.ok
    assert result.value is not None
    return result.value


def approve(trusted, session, request, key="action"):
    result = trusted.confirm_action(session, request)
    assert result.ok
    assert result.value is not None
    return WriteCredentials(idempotency_key=key, confirmation_token=result.value.token)


def booking(start="2026-01-06T15:00:00-05:00", contact_id="contact-001"):
    return ScheduleCallbackRequest(contact_id=contact_id, scheduled_for=start, phone=PHONE)


def consent(decision, channel="phone", scope="callback"):
    return RecordConsentRequest(
        contact_id="contact-001", channel=channel, scope=scope, decision=decision
    )


def test_new_contact_update_and_handoff_workflow(crm):
    repo, service, trusted, _ = crm
    public = open_session(trusted, "signup", None, allow_new_contact=True)
    request = CreateContactRequest(name=" New Prospect ", email=" LEAD@EXAMPLE.INVALID ")
    created = service.create_contact(public, request, approve(trusted, public, request))
    assert created.ok
    assert created.value.name == "New Prospect"
    assert created.value.email == "lead@example.invalid"
    assert service.find_contact(public, FindContactRequest()).code == Code.VERIFICATION_REQUIRED

    verified = open_session(trusted, "verified-new", created.value.id)
    update = UpdateContactRequest(
        contact_id=created.value.id, phone="+1 (202) 555-0120", email=None
    )
    updated = service.update_contact(verified, update, approve(trusted, verified, update))
    assert updated.value.phone == "+12025550120"
    assert updated.value.email is None
    assert service.find_contact(
        verified, FindContactRequest(phone="+1-202-555-0120")
    ).value == updated.value

    action = CreateHandoffRequest(contact_id=created.value.id, reason="Staff review requested")
    handoff = service.create_handoff(
        verified, action, approve(trusted, verified, action, "handoff")
    )
    assert handoff.ok
    assert repo.snapshot().handoffs[-1] == handoff.value


def test_public_handoff_and_private_lookup(crm):
    _, service, trusted, _ = crm
    public = open_session(trusted, "public", None)
    for email in ("amara.quill@example.invalid", "missing@example.invalid"):
        result = service.find_contact(public, FindContactRequest(email=email))
        assert result.code == Code.VERIFICATION_REQUIRED
        assert result.value is None
    assert service.check_availability(
        public, AvailabilityRequest(scheduled_for="2026-01-06T15:00:00-05:00")
    ).ok
    new_contact = CreateContactRequest(name="Prospect", email="new@example.invalid")
    assert trusted.confirm_action(public, new_contact).code == Code.ACCESS_DENIED
    linked = CreateHandoffRequest(contact_id="contact-001", reason="Private request")
    assert trusted.confirm_action(public, linked).code == Code.VERIFICATION_REQUIRED
    anonymous = CreateHandoffRequest(reason="Public enquiry")
    assert service.create_handoff(public, anonymous, approve(trusted, public, anonymous)).ok


def test_identity_is_not_a_tool_argument(crm):
    _, service, trusted, _ = crm
    session = open_session(trusted)
    forged = SessionContext(session.session_id, session.business_id, session.verified_contact_id)
    assert service.find_contact(forged, FindContactRequest()).code == Code.INVALID_SESSION
    with pytest.raises(ValidationError, match="Extra inputs"):
        FindContactRequest.model_validate({"verified_contact_id": "contact-001"})
    with pytest.raises(ValidationError, match="Extra inputs"):
        ScheduleCallbackRequest.model_validate({
            "contact_id": "contact-001", "phone": PHONE,
            "scheduled_for": "2026-01-06T20:00:00Z", "business_id": BUSINESS,
        })
    assert trusted.open_session(
        SessionBinding(session_id=session.session_id, business_id=BUSINESS)
    ).code == Code.SESSION_EXISTS


def test_cross_business_and_cross_contact_access(crm):
    _, service, trusted, _ = crm
    session = open_session(trusted)
    assert trusted.open_session(
        SessionBinding(session_id="wrong", business_id=SECOND, verified_contact_id="contact-001")
    ).code == Code.ACCESS_DENIED
    for target in ("contact-002", "contact-second", "contact-missing"):
        assert service.find_contact(
            session, FindContactRequest(contact_id=target)
        ).code == Code.ACCESS_DENIED
        request = UpdateContactRequest(contact_id=target, name="Other")
        assert service.update_contact(
            session, request, WriteCredentials(idempotency_key="unauthorized")
        ).code == Code.ACCESS_DENIED
    second = open_session(trusted, "second", "contact-second", business_id=SECOND)
    assert service.find_contact(second, FindContactRequest()).value.business_id == SECOND


@pytest.mark.parametrize(
    "identifiers", [{"email": " AMARA.QUILL@EXAMPLE.INVALID "}, {"phone": "+1 (202) 555-0101"}]
)
def test_normalized_duplicates_are_rejected(crm, identifiers):
    repo, service, trusted, _ = crm
    public = open_session(trusted, "signup", None, allow_new_contact=True)
    request = CreateContactRequest(name="Duplicate", **identifiers)
    before = repo.snapshot()
    result = service.create_contact(public, request, approve(trusted, public, request))
    assert result.code == Code.DUPLICATE_CONTACT
    assert repo.snapshot() == before


def test_identity_changes_cannot_collide_or_break_callback_reference(crm):
    repo, service, trusted, _ = crm
    session = open_session(trusted)
    before = repo.snapshot()
    duplicate = UpdateContactRequest(contact_id="contact-001", email="DEVON.LARK@example.invalid")
    remove_phone = UpdateContactRequest(contact_id="contact-001", phone=None)
    for key, request, code in (
        ("duplicate", duplicate, Code.DUPLICATE_CONTACT),
        ("remove-phone", remove_phone, Code.CONTACT_METHOD_REQUIRED),
    ):
        result = service.update_contact(session, request, approve(trusted, session, request, key))
        assert result.code == code
        assert repo.snapshot() == before


def test_missing_unknown_and_expired_confirmation(crm):
    repo, service, trusted, clock = crm
    session = open_session(trusted)
    action = booking()
    before = repo.snapshot()
    assert service.schedule_callback(
        session, action, WriteCredentials(idempotency_key="action")
    ).code == Code.MISSING_CONFIRMATION
    assert service.schedule_callback(
        session, action, WriteCredentials(idempotency_key="action", confirmation_token="bogus")
    ).code == Code.INVALID_CONFIRMATION
    credentials = approve(trusted, session, action)
    clock.now += timedelta(minutes=5)
    assert service.schedule_callback(session, action, credentials).code == Code.CONFIRMATION_EXPIRED
    assert repo.snapshot() == before


def test_confirmation_binding_normalization_and_replay(crm):
    repo, service, trusted, _ = crm
    session = open_session(trusted)
    parallel_session = open_session(trusted, "parallel")
    action = booking()
    proof = approve(trusted, session, action)
    equivalent = ScheduleCallbackRequest(
        contact_id="contact-001", phone="+1 (202) 555-0101", scheduled_for="2026-01-06T20:00:00Z"
    )
    altered = booking("2026-01-06T15:30:00-05:00")
    assert service.schedule_callback(session, altered, proof).code == Code.CONFIRMATION_MISMATCH
    assert service.schedule_callback(parallel_session, equivalent, proof).code == Code.CONFIRMATION_MISMATCH
    handoff = CreateHandoffRequest(contact_id="contact-001", reason="different operation")
    assert service.create_handoff(session, handoff, proof).code == Code.CONFIRMATION_MISMATCH
    created = service.schedule_callback(session, equivalent, proof)
    assert created.ok
    replay = service.schedule_callback(
        session, action, WriteCredentials(idempotency_key="action")
    )
    assert replay.ok and replay.replayed and created.value == replay.value
    reused = WriteCredentials(idempotency_key="new-key", confirmation_token=proof.confirmation_token)
    assert service.schedule_callback(session, action, reused).code == Code.CONFIRMATION_REUSED
    assert service.schedule_callback(session, altered, proof).code == Code.IDEMPOTENCY_CONFLICT
    assert service.create_handoff(session, handoff, proof).code == Code.IDEMPOTENCY_CONFLICT
    assert len(repo.snapshot().callbacks) == 2


def test_confirmed_update_distinguishes_omitted_fields_from_explicit_clear(crm):
    _, service, trusted, _ = crm
    session = open_session(trusted)
    action = UpdateContactRequest(contact_id="contact-001", name="Updated")
    proof = approve(trusted, session, action)
    altered = UpdateContactRequest(contact_id="contact-001", name="Updated", email=None)
    assert service.update_contact(session, altered, proof).code == Code.CONFIRMATION_MISMATCH
    assert service.update_contact(session, action, proof).ok


@pytest.mark.parametrize(
    ("start", "code"),
    [
        ("2026-01-06T15:00:00Z", Code.PAST_SLOT),
        ("2026-01-10T15:00:00-05:00", Code.OUTSIDE_CALLING_HOURS),
        ("2026-01-06T16:31:00-05:00", Code.OUTSIDE_CALLING_HOURS),
        ("2026-01-14T08:59:00-05:00", Code.OUTSIDE_CALLING_HOURS),
        ("2026-01-06T14:15:00-05:00", Code.SLOT_CONFLICT),
        ("2026-01-06T14:30:00-05:00", Code.OK),
        ("2026-01-06T16:30:00-05:00", Code.OK),
    ],
)
def test_callback_slot_rules(crm, start, code):
    _, service, trusted, _ = crm
    session = open_session(trusted)
    assert service.check_availability(session, AvailabilityRequest(scheduled_for=start)).code == code


def test_scheduling_requires_timezone_and_exact_current_phone(crm):
    _, service, trusted, _ = crm
    no_offset = open_session(trusted, "no-offset", utc_offset_minutes=None)
    action = booking()
    assert service.schedule_callback(
        no_offset, action, approve(trusted, no_offset, action)
    ).code == Code.TIMEZONE_REQUIRED
    session = open_session(trusted)
    wrong_phone = ScheduleCallbackRequest(
        contact_id="contact-001", phone="+12025550122", scheduled_for=action.scheduled_for
    )
    assert service.schedule_callback(
        session, wrong_phone, approve(trusted, session, wrong_phone)
    ).code == Code.PHONE_MISMATCH
    with pytest.raises(ValidationError, match="timezone"):
        AvailabilityRequest(scheduled_for="2026-01-06T15:00:00")


def test_out_of_range_instants_are_rejected(crm):
    _, service, trusted, _ = crm
    session = open_session(trusted, utc_offset_minutes=-840)
    with pytest.raises(ValidationError, match="supported UTC range"):
        AvailabilityRequest(scheduled_for="9999-12-31T23:59:59-14:00")
    request = AvailabilityRequest(scheduled_for="9999-12-31T23:45:00Z")
    assert service.check_availability(session, request).code == Code.INVALID_TIME


def test_concurrent_booking_is_atomic_and_business_scoped(crm):
    repo, service, trusted, _ = crm
    first = open_session(trusted, "first")
    second = open_session(trusted, "second")
    barrier = Barrier(2)

    def book(session, start):
        action = booking(start)
        assert service.check_availability(
            session, AvailabilityRequest(scheduled_for=start)
        ).ok
        proof = approve(trusted, session, action)
        barrier.wait(timeout=5)
        return service.schedule_callback(session, action, proof)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [
            pool.submit(book, first, "2026-01-06T15:00:00-05:00"),
            pool.submit(book, second, "2026-01-06T15:15:00-05:00"),
        ]
        assert sorted(job.result(timeout=5).code for job in results) == [Code.OK, Code.SLOT_CONFLICT]
    assert len(repo.snapshot().callbacks) == 2
    other = open_session(trusted, "other", "contact-second", business_id=SECOND)
    request = booking(contact_id="contact-second")
    assert service.schedule_callback(other, request, approve(trusted, other, request)).ok


def test_failed_reservation_does_not_write_or_consume_confirmation(crm):
    repo, service, trusted, clock = crm
    session = open_session(trusted)
    action = booking("2026-01-06T14:10:00-05:00")
    proof = approve(trusted, session, action)
    before = repo.snapshot()
    assert service.schedule_callback(session, action, proof).code == Code.SLOT_CONFLICT
    assert service.schedule_callback(session, action, proof).code == Code.SLOT_CONFLICT
    assert service.schedule_callback(session, booking(), proof).code == Code.IDEMPOTENCY_CONFLICT
    assert repo.snapshot() == before
    clock.now += timedelta(minutes=5)
    assert service.schedule_callback(session, action, proof).code == Code.CONFIRMATION_EXPIRED


def test_consent_denial_revocation_and_channel_scope(crm):
    _, service, trusted, _ = crm
    session = open_session(trusted)
    marketing = OutboundRequest(contact_id="contact-001", channel="phone", scope="marketing")
    email = OutboundRequest(contact_id="contact-001", channel="email", scope="callback")
    assert service.check_outbound_eligibility(session, CALLBACK).ok
    assert service.check_outbound_eligibility(session, marketing).code == Code.CONSENT_MISSING
    grant = consent("granted", channel="email")
    assert service.record_consent(
        session, grant, WriteCredentials(idempotency_key="email")
    ).code == Code.MISSING_CONFIRMATION
    assert service.record_consent(
        session, grant, approve(trusted, session, grant, "email")
    ).ok
    assert service.check_outbound_eligibility(session, email).ok
    assert service.record_consent(
        session, consent("denied"), WriteCredentials(idempotency_key="deny")
    ).ok
    assert service.check_outbound_eligibility(session, CALLBACK).code == Code.CONSENT_DENIED
    assert service.record_consent(
        session, consent("revoked"), WriteCredentials(idempotency_key="revoke")
    ).ok
    assert service.check_outbound_eligibility(session, CALLBACK).code == Code.CONSENT_REVOKED
    assert service.check_outbound_eligibility(session, email).ok
    assert service.check_outbound_eligibility(session, marketing).code == Code.CONSENT_MISSING


def test_booking_does_not_grant_consent_and_changed_phone_requires_new_consent(crm):
    repo, service, trusted, _ = crm
    session = open_session(trusted)
    action = booking()
    assert service.schedule_callback(session, action, approve(trusted, session, action)).ok
    assert len(repo.snapshot().consents) == 1
    update = UpdateContactRequest(contact_id="contact-001", phone="+12025550121")
    assert service.update_contact(session, update, approve(trusted, session, update, "update")).ok
    assert service.check_outbound_eligibility(session, CALLBACK).code == Code.CONSENT_MISSING
    grant = consent("granted")
    assert service.record_consent(session, grant, approve(trusted, session, grant, "new-grant")).ok
    assert service.check_outbound_eligibility(session, CALLBACK).ok


@pytest.mark.parametrize("change", ["destination", "opt-out"])
def test_stale_grant_confirmation_cannot_restore_outreach(crm, change):
    _, service, trusted, _ = crm
    session = open_session(trusted)
    grant = consent("granted")
    proof = approve(trusted, session, grant)
    if change == "destination":
        request = UpdateContactRequest(contact_id="contact-001", phone="+12025550121")
        assert service.update_contact(
            session, request, approve(trusted, session, request, "update")
        ).ok
        expected = Code.CONSENT_MISSING
    else:
        assert service.record_consent(
            session, consent("revoked"), WriteCredentials(idempotency_key="opt-out")
        ).ok
        expected = Code.CONSENT_REVOKED
    assert service.record_consent(session, grant, proof).code == Code.CONFIRMATION_MISMATCH
    assert service.check_outbound_eligibility(session, CALLBACK).code == expected


def test_repository_validation_failure_leaves_proof_available(crm, monkeypatch):
    repo, service, trusted, _ = crm
    session = open_session(trusted)
    action = booking()
    proof = approve(trusted, session, action)
    before = repo.snapshot()
    with monkeypatch.context() as patch:
        patch.setattr("voiceops.crm._id", lambda kind: "callback-001")
        assert service.schedule_callback(session, action, proof).code == Code.RECORD_CONFLICT
    assert repo.snapshot() == before
    assert service.schedule_callback(session, action, proof).ok


def test_retry_hours_limit_and_idempotent_attempts(crm):
    _, service, trusted, clock = crm
    session = open_session(trusted)
    clock.now = datetime.fromisoformat("2026-01-09T14:00:00Z")  # Friday 09:00
    attempt = PhoneAttemptRequest(contact_id="contact-001", scope="callback", outcome="unanswered")
    first = WriteCredentials(idempotency_key="attempt-one")
    assert trusted.record_phone_attempt(session, attempt, first).ok
    assert trusted.record_phone_attempt(session, attempt, first).replayed
    assert service.check_outbound_eligibility(session, CALLBACK).code == Code.RETRY_TOO_EARLY
    clock.now = datetime.fromisoformat("2026-01-10T15:00:00Z")  # Saturday 10:00
    assert service.check_outbound_eligibility(session, CALLBACK).code == Code.OUTSIDE_CALLING_HOURS
    clock.now = datetime.fromisoformat("2026-01-12T14:00:00Z")  # Monday 09:00
    assert service.check_outbound_eligibility(session, CALLBACK).ok
    assert trusted.record_phone_attempt(
        session, attempt, WriteCredentials(idempotency_key="attempt-two")
    ).ok
    assert service.check_outbound_eligibility(session, CALLBACK).code == Code.RETRY_LIMIT_REACHED


@pytest.mark.parametrize(
    ("outcome", "code"),
    [("answered", Code.ALREADY_REACHED), ("unanswered", Code.RETRY_WINDOW_MISSED)],
)
def test_retry_is_blocked_after_answer_or_missed_day(crm, outcome, code):
    _, service, trusted, clock = crm
    session = open_session(trusted)
    attempt = PhoneAttemptRequest(contact_id="contact-001", scope="callback", outcome=outcome)
    assert trusted.record_phone_attempt(
        session, attempt, WriteCredentials(idempotency_key="attempt")
    ).ok
    clock.now += timedelta(days=2)
    assert service.check_outbound_eligibility(session, CALLBACK).code == code


def test_snapshots_repositories_and_audit_are_independent(crm, dataset):
    repo, service, trusted, clock = crm
    session = open_session(trusted, "raw-session-id")
    other_repo = InMemoryCRMRepository(dataset)
    other_service = CRMService(other_repo, clock=clock)
    assert other_service.find_contact(session, FindContactRequest()).code == Code.INVALID_SESSION
    action = CreateHandoffRequest(contact_id="contact-001", reason="private free text")
    credentials = approve(trusted, session, action, "raw-idempotency-key")
    created = service.create_handoff(session, action, credentials)
    assert created.ok
    assert other_repo.snapshot() == dataset

    object.__setattr__(created.value, "reason", "modified result")
    snapshot = repo.snapshot()
    object.__setattr__(snapshot.handoffs[-1], "reason", "modified snapshot")
    assert repo.snapshot().handoffs[-1].reason == action.reason
    retry = service.create_handoff(session, action, credentials)
    assert retry.replayed and retry.value.reason == action.reason
    assert service.find_contact(session, FindContactRequest(contact_id="contact-002")).code == Code.ACCESS_DENIED

    audit = repo.audit_snapshot()
    assert audit[-1].operation == Operation.FIND_CONTACT
    assert audit[-1].code == Code.ACCESS_DENIED
    assert audit[-2].replayed
    logs = "\n".join(event.model_dump_json() for event in audit)
    for secret in (
        PHONE, "contact-001", "raw-session-id", "raw-idempotency-key", action.reason,
        credentials.confirmation_token.get_secret_value(),
    ):
        assert secret not in logs
    object.__setattr__(audit[-1], "code", Code.OK)
    assert repo.audit_snapshot()[-1].code == Code.ACCESS_DENIED
