"""Process-local storage for the CRM and its safety state."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from threading import RLock

from voiceops.crm_types import AuditEvent, PhoneAttempt, SessionBinding, SessionContext
from voiceops.dataset import Dataset
from voiceops.models import Callback, Consent, ConsentChannel, Contact, Handoff

CRMRecord = Contact | Callback | Consent | Handoff


@dataclass(frozen=True, slots=True)
class _Session:
    binding: SessionBinding
    audit_ref: str


@dataclass(slots=True)
class _Approval:
    session_id: str
    fingerprint: str
    expires_at: datetime
    used: bool = False


@dataclass(slots=True)
class _Write:
    fingerprint: str
    record: CRMRecord | PhoneAttempt | None = None


class InMemoryCRMRepository:
    """Owns the dataset, lock and process-local safety ledgers.

    The service holds the lock across validation, writes and audit. Internal
    helpers are used only while that lock is held.
    """

    def __init__(self, dataset: Dataset) -> None:
        self._data = Dataset.model_validate(dataset.model_dump())
        identifiers: set[tuple[str, str, str]] = set()
        for contact in self._data.contacts:
            for kind, value in (("email", contact.email), ("phone", contact.phone)):
                if value is not None:
                    key = (contact.business_id, kind, value.lower())
                    if key in identifiers:
                        raise ValueError("dataset has duplicate normalized contact identifiers")
                    identifiers.add(key)

        self._lock = RLock()
        self._sessions: dict[SessionContext, _Session] = {}
        self._session_ids: set[str] = set()
        self._approvals: dict[str, _Approval] = {}
        self._writes: dict[tuple[str, str], _Write] = {}
        self._attempts: list[PhoneAttempt] = []
        self._consent_floor: dict[tuple[str, str, ConsentChannel], int] = {}
        self._audit: list[AuditEvent] = []

    def snapshot(self) -> Dataset:
        """Return an independent administrative snapshot of business records."""
        with self._lock:
            return self._data.model_copy(deep=True)

    def audit_snapshot(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(event.model_copy(deep=True) for event in self._audit)

    def _contact(self, business_id: str, contact_id: str) -> Contact | None:
        return next(
            (
                contact
                for contact in self._data.contacts
                if contact.business_id == business_id and contact.id == contact_id
            ),
            None,
        )

    def _duplicate_contact(self, candidate: Contact) -> bool:
        for contact in self._data.contacts:
            if contact.business_id != candidate.business_id or contact.id == candidate.id:
                continue
            if candidate.email and contact.email and candidate.email.lower() == contact.email.lower():
                return True
            if candidate.phone and candidate.phone == contact.phone:
                return True
        return False

    def _put(
        self, record: CRMRecord, *, replace: bool = False,
        before_commit: Callable[[], None] | None = None,
    ) -> None:
        collections = {
            Contact: "contacts",
            Callback: "callbacks",
            Consent: "consents",
            Handoff: "handoffs",
        }
        collection = collections[type(record)]
        data = self._data.model_dump()
        records = list(data[collection])
        for index, current in enumerate(records):
            if replace and current["id"] == record.id:
                records[index] = record.model_dump()
                break
        else:
            records.append(record.model_dump())
        data[collection] = records
        validated = Dataset.model_validate(data)
        if before_commit is not None:
            before_commit()
        self._data = validated
