"""Deterministic offline walkthrough of Phase 1.2."""

from datetime import datetime
from importlib.resources import as_file, files

from voiceops.crm import CRMService, TrustedCRM
from voiceops.crm_repository import InMemoryCRMRepository
from voiceops.crm_types import (
    AvailabilityRequest,
    Code,
    FindContactRequest,
    OutboundRequest,
    RecordConsentRequest,
    Result,
    ScheduleCallbackRequest,
    SessionBinding,
    WriteCredentials,
)
from voiceops.dataset import load_dataset


def _expect(label: str, result: Result, code: Code = Code.OK) -> None:
    print(f"{label}: {result.code}")
    if result.code != code:
        raise RuntimeError(f"demo expected {code} for {label}")


def main() -> int:
    with as_file(files("voiceops").joinpath("data", "rooftop_solar.json")) as path:
        repo = InMemoryCRMRepository(load_dataset(path))
    service = CRMService(repo, clock=lambda: datetime.fromisoformat("2026-01-06T15:00:00Z"))
    trusted = TrustedCRM(service)

    def state(label: str) -> None:
        snapshot = repo.snapshot()
        print(
            f"{label}: {len(snapshot.contacts)} contacts, {len(snapshot.callbacks)} callbacks, "
            f"{len(snapshot.consents)} consent records, {len(snapshot.handoffs)} handoffs"
        )

    state("Before")
    business_id = "business-lantern-ridge"
    contact_id = "contact-001"
    verified = trusted.open_session(
        SessionBinding(
            session_id="demo-verified", business_id=business_id,
            verified_contact_id=contact_id, utc_offset_minutes=-300,
        )
    )
    _expect("Trusted fixture session", verified)
    session = verified.value
    assert session is not None
    _expect("Identify verified customer", service.find_contact(session, FindContactRequest()))

    requested_time = "2026-01-06T15:00:00-05:00"
    _expect(
        "Callback availability",
        service.check_availability(session, AvailabilityRequest(scheduled_for=requested_time)),
    )
    action = ScheduleCallbackRequest(
        contact_id=contact_id, scheduled_for=requested_time, phone="+12025550101"
    )
    # This fixture represents a trusted application after a simulated readback.
    confirmation = trusted.confirm_action(session, action)
    _expect("Exact callback action confirmed", confirmation)
    assert confirmation.value is not None
    _expect(
        "Callback creation",
        service.schedule_callback(
            session, action,
            WriteCredentials(
                idempotency_key="demo-booking", confirmation_token=confirmation.value.token
            ),
        ),
    )
    _expect(
        "Read another contact",
        service.find_contact(session, FindContactRequest(contact_id="contact-002")),
        Code.ACCESS_DENIED,
    )

    callback = OutboundRequest(contact_id=contact_id, channel="phone", scope="callback")
    marketing = OutboundRequest(contact_id=contact_id, channel="phone", scope="marketing")
    _expect("Callback outreach", service.check_outbound_eligibility(session, callback))
    _expect(
        "Marketing outreach", service.check_outbound_eligibility(session, marketing),
        Code.CONSENT_MISSING,
    )
    _expect(
        "Verified callback opt-out",
        service.record_consent(
            session,
            RecordConsentRequest(
                contact_id=contact_id, channel="phone", scope="callback", decision="revoked"
            ),
            WriteCredentials(idempotency_key="demo-opt-out"),
        ),
    )
    _expect(
        "Callback outreach after opt-out", service.check_outbound_eligibility(session, callback),
        Code.CONSENT_REVOKED,
    )
    state("After")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
