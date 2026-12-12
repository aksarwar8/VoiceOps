"""Load one JSON snapshot and validate its relationships."""

import json
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from voiceops.models import (
    Business,
    BusinessPolicy,
    Callback,
    Consent,
    Contact,
    Handoff,
    KnowledgeFact,
)


class Dataset(BaseModel):
    """A validated snapshot that can contain multiple businesses."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    businesses: Annotated[tuple[Business, ...], Field(min_length=1)]
    knowledge_facts: tuple[KnowledgeFact, ...]
    business_policies: tuple[BusinessPolicy, ...]
    contacts: tuple[Contact, ...]
    callbacks: tuple[Callback, ...]
    consents: tuple[Consent, ...]
    handoffs: tuple[Handoff, ...]

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        business_records = (
            self.knowledge_facts,
            self.business_policies,
            self.contacts,
            self.callbacks,
            self.consents,
            self.handoffs,
        )
        seen: set[str] = set()
        for group in (self.businesses, *business_records):
            for record in group:
                if record.id in seen:
                    raise ValueError(f"duplicate record ID {record.id!r}")
                seen.add(record.id)

        business_ids = {business.id for business in self.businesses}
        for group in business_records:
            for record in group:
                if record.business_id not in business_ids:
                    raise ValueError(f"{record.id!r} references unknown business {record.business_id!r}")

        contacts = {contact.id: contact for contact in self.contacts}
        for record in (*self.callbacks, *self.consents, *self.handoffs):
            if record.contact_id is None:
                continue
            contact = contacts.get(record.contact_id)
            if contact is None:
                raise ValueError(f"{record.id!r} references unknown contact {record.contact_id!r}")
            if contact.business_id != record.business_id:
                raise ValueError(f"{record.id!r} references a contact belonging to another business")

        for callback in self.callbacks:
            if contacts[callback.contact_id].phone is None:
                raise ValueError(f"{callback.id!r} references a contact without a phone")
        return self


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_json(path: str | Path) -> object:
    """Read UTF-8 JSON, rejecting repeated keys in every object."""
    payload = Path(path).read_text(encoding="utf-8")
    return json.loads(payload, object_pairs_hook=_unique_object)


def load_dataset(path: str | Path) -> Dataset:
    """Read a UTF-8 JSON file and return a validated snapshot."""
    return Dataset.model_validate(load_json(path))
