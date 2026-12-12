import json
from datetime import timedelta
from importlib.resources import as_file, files

import pytest
from pydantic import ValidationError

from voiceops.dataset import Dataset, load_dataset


@pytest.fixture
def payload():
    resource = files("voiceops").joinpath("data", "rooftop_solar.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def test_bundled_dataset_loads():
    with as_file(files("voiceops").joinpath("data", "rooftop_solar.json")) as path:
        dataset = load_dataset(path)

    assert len(dataset.businesses) == 1
    assert len(dataset.knowledge_facts) == 9
    assert len(dataset.business_policies) == 10
    assert len(dataset.contacts) == 10
    assert len(dataset.callbacks) == len(dataset.consents) == len(dataset.handoffs) == 1
    assert all(fact.is_synthetic for fact in dataset.knowledge_facts)
    assert all(contact.email.endswith("@example.invalid") for contact in dataset.contacts)
    assert dataset.callbacks[0].scheduled_for.utcoffset() == timedelta(hours=-5)
    assert dataset.contacts[1].phone is None
    assert Dataset.model_validate_json(dataset.model_dump_json()) == dataset


@pytest.mark.parametrize(
    ("collection", "field", "value", "message"),
    [
        ("businesses", "name", "  ", "at least 1 character"),
        ("businesses", "id", "Bad ID", "pattern"),
        ("businesses", "created_at", "2026-01-05T10:00:00", "timezone"),
        ("businesses", "created_at", 1_700_000_000, "ISO 8601"),
        ("knowledge_facts", "is_synthetic", "true", "valid boolean"),
        ("business_policies", "category", "pricing", "communication"),
        ("contacts", "email", "fake@@example.invalid", "ASCII address format"),
        ("contacts", "phone", "202-555-0101", "pattern"),
        ("contacts", "extra_field", "unexpected", "Extra inputs"),
        ("callbacks", "status", "waiting", "scheduled"),
        ("callbacks", "status", "completed", "closed_at is required"),
        ("callbacks", "closed_at", "2026-01-07T00:00:00Z", "closed_at is required"),
        ("callbacks", "scheduled_for", "2026-01-05T14:00:00+01:00", "cannot precede"),
        ("consents", "decision", "maybe", "granted"),
        ("handoffs", "status", "resolved", "resolved_at is required"),
        ("handoffs", "resolved_at", "2026-01-07T00:00:00Z", "resolved_at is required"),
    ],
)
def test_rejects_invalid_fields(payload, collection, field, value, message):
    payload[collection][0][field] = value
    with pytest.raises(ValidationError, match=message):
        Dataset.model_validate(payload)


def test_contact_requires_a_contact_method(payload):
    payload["contacts"][1]["email"] = None
    with pytest.raises(ValidationError, match="requires an email or phone"):
        Dataset.model_validate(payload)


def test_accepts_closed_callback_and_resolved_anonymous_handoff(payload):
    payload["callbacks"][0].update(status="completed", closed_at="2026-01-06T19:15:00Z")
    payload["handoffs"][0].update(
        contact_id=None, status="resolved", resolved_at="2026-01-05T17:00:00Z"
    )
    dataset = Dataset.model_validate(payload)
    assert dataset.callbacks[0].closed_at is not None
    assert dataset.handoffs[0].resolved_at is not None
    assert dataset.handoffs[0].contact_id is None


def test_rejects_closing_before_creation(payload):
    payload["callbacks"][0].update(status="cancelled", closed_at="2026-01-05T15:29:00Z")
    with pytest.raises(ValidationError, match="closed_at cannot precede created_at"):
        Dataset.model_validate(payload)


@pytest.mark.parametrize("same_collection", [True, False])
def test_rejects_duplicate_ids(payload, same_collection):
    if same_collection:
        payload["contacts"][1]["id"] = payload["contacts"][0]["id"]
    else:
        payload["contacts"][0]["id"] = payload["knowledge_facts"][0]["id"]
    with pytest.raises(ValidationError, match="duplicate record ID"):
        Dataset.model_validate(payload)


@pytest.mark.parametrize(
    "collection", ["knowledge_facts", "business_policies", "contacts", "callbacks", "consents", "handoffs"]
)
def test_rejects_unknown_business(payload, collection):
    payload[collection][0]["business_id"] = "business-missing"
    with pytest.raises(ValidationError, match="unknown business"):
        Dataset.model_validate(payload)


@pytest.mark.parametrize("collection", ["callbacks", "consents", "handoffs"])
def test_rejects_unknown_contact(payload, collection):
    payload[collection][0]["contact_id"] = "contact-missing"
    with pytest.raises(ValidationError, match="unknown contact"):
        Dataset.model_validate(payload)


@pytest.fixture
def two_businesses(payload):
    first = payload["businesses"][0]
    payload["businesses"].append({**first, "id": "business-second", "name": "Second Demo"})
    payload["contacts"].append(
        {**payload["contacts"][0], "id": "contact-second", "business_id": "business-second"}
    )
    return payload


@pytest.mark.parametrize("collection", ["callbacks", "consents", "handoffs"])
def test_rejects_cross_business_contact(two_businesses, collection):
    two_businesses[collection][0]["contact_id"] = "contact-second"
    with pytest.raises(ValidationError, match="contact belonging to another business"):
        Dataset.model_validate(two_businesses)


def test_accepts_independent_businesses(two_businesses):
    two_businesses["callbacks"].append(
        {
            **two_businesses["callbacks"][0],
            "id": "callback-second",
            "business_id": "business-second",
            "contact_id": "contact-second",
        }
    )
    dataset = Dataset.model_validate(two_businesses)
    assert len(dataset.businesses) == 2
    assert dataset.callbacks[1].contact_id == "contact-second"


def test_rejects_callback_for_contact_without_phone(payload):
    payload["callbacks"][0]["contact_id"] = "contact-002"
    with pytest.raises(ValidationError, match="contact without a phone"):
        Dataset.model_validate(payload)


@pytest.mark.parametrize(
    ("content", "error", "message"),
    [
        ("{", json.JSONDecodeError, "Expecting"),
        ('{"businesses": [], "businesses": []}', ValueError, "duplicate JSON key"),
        ('{"businesses": []}', ValidationError, "Field required"),
    ],
)
def test_loader_rejects_invalid_json_file(tmp_path, content, error, message):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(error, match=message):
        load_dataset(path)
