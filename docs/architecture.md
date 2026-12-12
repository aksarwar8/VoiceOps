# VoiceOps Phase 1.1 architecture

The CLI selects the bundled demo or a caller-supplied UTF-8 JSON file. The loader parses the file, validates record fields with Pydantic and validates relationships across the resulting snapshot. A successful load returns an immutable `Dataset`. The CLI uses it to print record counts. The domain models depend on Pydantic and the standard library.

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

## Design decisions and limits

Facts describe the business and carry a synthetic-data marker. Policies describe expected behavior in plain text so they can be reviewed alongside the data. This phase checks policy structure and record consistency. Policy enforcement, consent history interpretation, contact verification and execution of callbacks or handoffs require application logic in a later phase.

The JSON snapshot is read into memory. Business isolation here concerns data references. Caller authorization, persistent storage and concurrent writes are outside this phase. Email validation checks a practical ASCII format, and phone validation checks international number shape. Reachability and ownership verification are outside both checks.

The local CLI and data contracts are the entire Phase 1.1 interface. Retrieval, LLM calls, agents, PostgreSQL, FastAPI, voice, frontend and deployment are outside this phase.
