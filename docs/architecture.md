# VoiceOps architecture

The Phase 1.1 CLI loads the bundled business fixture or a caller-supplied UTF-8 JSON file and prints validated record counts. The loader uses Pydantic to validate fields and checks relationships across the whole snapshot. Phase 1.2 uses that same `Dataset` to initialize an in-memory CRM. The domain models depend on Pydantic and the standard library.

## Record schemas

Every record requires `id` and `created_at`. All records other than `Business` also require `business_id`, which refers to a `Business.id`. IDs are caller-assigned, stable and 1 to 64 characters long. They consist of lowercase letters and digits, with single hyphens allowed between groups. A snapshot uses a single ID namespace across all businesses and record types. Timestamps are timezone-aware datetimes and are represented as ISO 8601 strings in JSON. Comparisons use the instant represented by the timestamp, including its offset.

All fields below are required unless marked optional. Optional fields accept JSON `null` and default to `None`. Text fields are trimmed and must contain at least one character.

| Model | Purpose | Additional fields |
| --- | --- | --- |
| `Business` | Identifies the business that owns records. | `name`, `description` (text) |
| `KnowledgeFact` | Stores a statement for answering an enquiry. | `category` (`service`, `eligibility`, `process`, `support`), `title` and `content` (text), `is_synthetic` (boolean) |
| `BusinessPolicy` | States a rule for staff or a future application to follow. | `category` (`communication`, `qualification`, `commercial`, `privacy`, `escalation`), `title` and `rule` (text) |
| `Contact` | Holds a name and contact methods within a business. | `name` (text), `email` (optional ASCII address), `phone` (optional international format with a leading `+` and digits). At least one contact method is required. |
| `Callback` | Records a scheduled call or its terminal state. | `contact_id` (ID), `scheduled_for` (timestamp), `status` (`scheduled`, `completed`, `cancelled`), `closed_at` (optional timestamp, required for terminal states) |
| `Consent` | Records one consent decision for a specific purpose and channel. | `contact_id` (ID), `channel` (`phone`, `email`), `scope` (`callback`, `marketing`), `decision` (`granted`, `denied`, `revoked`), `source` (text describing where the decision came from). `created_at` records when it was captured. |
| `Handoff` | Records an enquiry for staff follow-up, including anonymous enquiries. | `contact_id` (optional ID), `reason` (text), `status` (`open`, `resolved`), `resolved_at` (optional timestamp, required when resolved) |

## Snapshot validation

- The JSON object requires seven arrays named `businesses`, `knowledge_facts`, `business_policies`, `contacts`, `callbacks`, `consents` and `handoffs`. At least one business is required. Other arrays may be empty. Unknown fields and repeated JSON keys are rejected.
- Each owned record must reference a business in the snapshot. Each supplied contact reference must identify an existing contact owned by the same business. Callbacks also require that contact to have a phone number.
- A callback's scheduled time and any closure time must be at or after its creation time. A callback can close before its scheduled time, for example when it is cancelled. A handoff's resolution time must be at or after its creation time.
- Frozen records and tuple collections preserve the validated snapshot during normal use. Use `load_dataset` or Pydantic validation to create a fresh snapshot after editing source data.

## CRM interfaces

`crm_types.py` defines the inputs, outputs and reason codes. The application supplies a registered `SessionContext` separately from each operation's request. Writes also take `WriteCredentials` with an idempotency key and, when required, a confirmation token. Each operation returns `Result[T]` with a `Code`, an optional value and a `replayed` flag. Malformed request fields raise Pydantic validation errors before the service runs.

| `CRMService` operation | Request | Success value |
| --- | --- | --- |
| `find_contact` | `FindContactRequest` | The verified caller's `Contact` |
| `create_contact` | `CreateContactRequest` | New `Contact` |
| `update_contact` | `UpdateContactRequest` | Updated `Contact` |
| `check_availability` | `AvailabilityRequest` | Available `Slot` |
| `schedule_callback` | `ScheduleCallbackRequest` | Scheduled `Callback` |
| `create_handoff` | `CreateHandoffRequest` | Open `Handoff` |
| `record_consent` | `RecordConsentRequest` | New `Consent` event |
| `check_outbound_eligibility` | `OutboundRequest` | `True` when eligible, otherwise a reason code |

`InMemoryCRMRepository` owns business records, sessions, confirmations, idempotency records, consent cutoffs, phone attempt history and audit events. `CRMService` applies authorization and business rules. `snapshot()` and `audit_snapshot()` return independent administrative copies and belong in application or test code. Service responses also detach from repository state.

## Identity and confirmation

- The application authenticates or verifies its caller before calling `TrustedCRM.open_session(SessionBinding(...))`. A registered session binds an application-supplied unique session ID to one business and an optional verified contact. It also carries optional permission to create a new contact and a trusted UTC offset. A contact ID in a request selects a target. It never grants access. A constructed or copied context is rejected because the repository recognizes the registered handle by identity. A newly verified caller needs a new session.
- Unverified sessions can check calendar availability, request an anonymous handoff and create a contact when their trusted binding permits it. Lookup requires verification even when a supplied email or phone matches. Verified callers can access only their own contact. Confirmed contact creation and updates compare email addresses case-insensitively and normalize international phone punctuation within the business. A confirmed signup can learn that an identifier conflicts, but receives no existing contact details.
- The application presents the normalized action for caller approval before invoking `TrustedCRM.confirm_action`. For a callback, the readback includes the current contact phone, time and trusted local offset. Confirmation and session issuance stay outside the tool registry. The test fixture simulates that boundary and provides no authentication.
- A confirmation expires after five minutes and is consumed only by a committed write. Its digest is bound to the registered session and therefore its business and verified contact, the operation, and the exact normalized arguments. Equivalent timestamp offsets and contact formatting normalize consistently. Omitted update fields remain distinct from explicit clears. Consent grants require confirmation for the current contact method and consent history. A later consent decision or a different destination makes the prior grant approval stale. A verified caller's denial or revocation can be recorded immediately.

## Atomicity, idempotency and audit

The repository uses a single process-local lock. Each service operation checks identity and policy, validates a proposed dataset write, and updates confirmation, idempotency and audit state under that lock. A failed write leaves CRM records and the confirmation unchanged. Callback availability is checked again while saving.

Idempotency keys are scoped to a session across all write operations. Once the request passes authorization and any required confirmation, its key binds to its normalized arguments, even if a business rule then rejects the write. The same request can retry. A different operation or payload with that key returns `idempotency_conflict`. After a successful write, an exact retry returns the original result with `replayed=True`, including after confirmation expiry. A retry with a different key needs its own unused proof.

Audit events capture the operation, result code, timestamp, optional confirmed operation, business ID, an internal session reference and whether the response was replayed. They omit tokens, raw session IDs, raw idempotency keys, contact identifiers and free text. Application adapters are responsible for safely handling errors raised during request parsing.

## Callback and outbound rules

The fixture policies specify a callback readback, weekdays from 09:00 to 17:00 in the customer's local time, and one retry on the next business day after an unanswered call if consent still applies. Phase 1.2 implements these rules explicitly in Python. The fixture's policy text remains documentation, so editing that text leaves the service rules unchanged.

- **Scheduling.** The request must identify the verified contact's current phone and a future timezone-aware instant. The entire 30-minute slot must fit within local calling hours. Each business has one shared callback calendar. Scheduled slots use half-open intervals, so adjacent slots can coexist. Availability and conflicts are scoped to the business. The clock is injectable. The trusted session supplies the applicable fixed UTC offset. Existing cancellations and completions leave the slot free.
- **Consent.** Eligibility uses the latest effective event by business, contact, channel and scope. Events in the future are ignored. Equal timestamps follow append order. Missing, denied and revoked consent have distinct reason codes. Changing a normalized phone or email requires fresh consent for that channel. Scheduling a callback leaves all consent decisions unchanged.
- **Phone attempts.** With consent, a contact phone and valid local hours, the first attempt is eligible. An unanswered attempt permits one retry on the next weekday. A recorded answer or exhausted retry blocks further attempts for that contact and scope. The rule treats Monday through Friday as business days without a holiday calendar. `TrustedCRM.record_phone_attempt` checks eligibility and records an application-supplied outcome at the current clock time. Email eligibility checks consent and the presence of an email address.

## Limits

The in-memory implementation is for one process. Restarts discard CRM writes, sessions, confirmation state, idempotency entries, attempt history, contact-method consent cutoffs and audit events. A dataset snapshot contains business records only. The service scans collections and validates the complete snapshot on writes. The ledgers have no background cleanup or storage cap.

The application owns caller verification, contact-method ownership, rate limiting, and the offset applicable to the customer and date. Fixed offsets require the application to account for daylight-saving changes. The retry ledger has no campaign reset. Eligibility is a point-in-time check. A callback is a calendar reservation and does not initiate communication. There is no telephony, LLM integration, retrieval, database, HTTP API or frontend in Phase 1.2.
