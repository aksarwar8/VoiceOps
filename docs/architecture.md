# VoiceOps architecture

The Phase 1.1 CLI loads the bundled business fixture or a caller-supplied UTF-8 JSON file and prints validated record counts. The loader uses Pydantic to validate fields and checks relationships across the whole snapshot. Phase 1.2 uses the `Dataset` to initialize an in-memory CRM. Phase 2.1 uses its knowledge facts to build an offline search index independently of the CRM. The domain models depend on Pydantic and the standard library.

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

## CRM limits

The in-memory implementation is for one process. Restarts discard CRM writes, sessions, confirmation state, idempotency entries, attempt history, contact-method consent cutoffs and audit events. A dataset snapshot contains business records only. The service scans collections and validates the complete snapshot on writes. The ledgers have no background cleanup or storage cap.

The application owns caller verification, contact-method ownership, rate limiting, and the offset applicable to the customer and date. Fixed offsets require the application to account for daylight-saving changes. The retry ledger has no campaign reset. Eligibility is a point-in-time check. A callback is a calendar reservation and does not initiate communication.

## Knowledge chunks and search

`build_chunks(facts)` emits one frozen `KnowledgeChunk` per `KnowledgeFact` in canonical business and chunk ID order. The chunk ID is the fact ID followed by `:0`. The chunk also retains the original fact ID, business ID, category, title, content and synthetic marker. Validation rejects repeated chunk IDs, invalid source prefixes and titles or content without searchable tokens. The retrieval corpus accepts knowledge facts only. Business policies stay in their separate dataset collection.

`BM25Retriever` and `KeywordOverlapRetriever` implement the `Retriever.search(SearchRequest)` interface. A request carries a business ID, query, optional category and positive integer `top_k`. Each `RankedChunk` carries a one-based rank, score and complete source chunk. The business ID scopes the corpus before scoring. The application is responsible for selecting an authorized business ID. Category filtering narrows the candidates while preserving corpus statistics for that business. Empty queries, unknown businesses, empty indexes and all-zero matches return an empty tuple. Equal positive scores sort by chunk ID.

### Tokenization and scoring

Both engines index title and content together. The tokenizer applies Unicode NFKC and case folding, splits most punctuation and hyphens, normalizes curly apostrophes, and expands common negated contractions into a stem and `not`. It keeps negation and other function words. Decimal tokens and leading minus signs are preserved, and quantities joined to alphabetic units split into separate tokens. Commas act as separators. The tokenizer does not interpret units, thousands separators, word order, stemming or synonyms.

Keyword overlap counts distinct query tokens that occur in a document. BM25 scores each distinct matching query token using its document term frequency `tf`, document frequency `df`, business corpus size `N`, document length `dl`, and business average length `avgdl`.

```text
IDF = ln(1 + (N - df + 0.5) / (df + 0.5))
term score = IDF * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
```

The index sums those term scores. The defaults are `k1=1.5` and `b=0.75`. Positive finite `k1` controls term-frequency saturation and `b` from 0 to 1 controls length normalization. Zero-score results are excluded. Scores are lexical ranking values. They cannot establish support for an answer. Both indexes scan the selected business corpus in memory.

## Offline retrieval evaluation

The benchmark has 36 original synthetic questions against nine chunks. Development contains 18 answerable and six unanswerable questions. Provisional review contains nine answerable and three unanswerable questions. The splits share the same corpus and contain distinct question IDs and normalized question text. Cases cover direct, paraphrased, multi-fact and ambiguous questions, plus unsupported requests in the unanswerable set. Ambiguous answerable cases label plausible supporting evidence. Authorship and judgments come from this implementation, and the provisional split provides neither independent human judgments nor production evidence. Labels were set before scoring.

The evaluator uses binary fact-level relevance. It checks that every label refers to a fact in the benchmark business. For an answerable question at K, recall is the fraction of labeled facts retrieved and precision divides relevant hits by K, even if fewer results are returned. Hit rate is one when any relevant fact is retrieved. MRR is the reciprocal of the first relevant rank, or zero for a miss. nDCG discounts relevant ranks by `1 / log2(rank + 1)` and divides by the ideal ranking. Repeated hits for a fact earn credit only once. Metrics are macro-averaged over answerable questions at K = 1, 3 and 5. Unanswerable cases report the fraction with at least one result. An empty retrieval result is distinct from an agent abstaining.

The following measurements use the bundled fixture and default BM25 settings. The table combines both splits.

| Engine | K | Recall | Precision | Hit rate | MRR | nDCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword overlap | 1 | 0.5741 | 0.7037 | 0.7037 | 0.7037 | 0.7037 |
| BM25 | 1 | 0.5741 | 0.7037 | 0.7037 | 0.7037 | 0.7037 |
| Keyword overlap | 3 | 0.7963 | 0.3333 | 0.8519 | 0.7716 | 0.7493 |
| BM25 | 3 | 0.8704 | 0.3827 | 0.8889 | 0.7840 | 0.8007 |
| Keyword overlap | 5 | 0.8519 | 0.2222 | 0.8889 | 0.7809 | 0.7787 |
| BM25 | 5 | 0.9444 | 0.2444 | 0.9630 | 0.8006 | 0.8310 |

At K = 5, development recall was 0.8611 for overlap and 0.9167 for BM25. Provisional review recall was 0.8333 and 1.0000 respectively. Both methods returned results for 8 of 9 unanswerable questions at every cutoff, including all three in provisional review. Both missed the battery fact for “Could I add a way to store midday generation for later?” BM25 found the written quote for “What paperwork can I expect around an installation?” but missed the owner orientation fact. Those misses illustrate sensitivity to vocabulary and incomplete coverage of multi-fact intent.

One Windows run on Python 3.11.9 measured 0.400 ms to index keyword overlap and 0.775 ms to index BM25. Median search latency was 0.019 ms and 0.040 ms respectively, with p95 values of 0.039 ms and 0.078 ms. Index time excludes dataset loading and chunk construction. Search timing uses 20 measured calls per question and engine after a ranking pass per question. These local microbenchmarks vary with the machine and workload.

`python -m voiceops.retrieval_eval` writes `rankings.json` with configuration, corpus and benchmark fingerprints, metrics by split, and per-query ranks and outcomes. `timing.json` holds timing measurements separately. The fixture has a single fictional business and a small, static corpus. Phase 2.1 evaluates retrieval only. Answer generation, embeddings, vector databases and external services are outside this phase.

## Single-agent text runtime

`AgentSession.send(text)` runs one loop for one caller. Function calling lets the model ask the application to execute a named function by returning a call ID and JSON arguments. VoiceOps validates the call and runs the permitted local handler. The runtime pairs each accepted call with exactly one JSON result carrying the same call ID. It returns the batch to the model in the same order and repeats until final text or a limit. Calls dispatch sequentially. An oversized batch or a batch with duplicate IDs is rejected before dispatch.

`provider.py` defines `ModelProvider.respond(ModelRequest) -> ModelReply`. Requests contain instructions, transcript items, tool definitions and a remaining time budget. Replies carry text, calls and optional input and output token counts. `ScriptedProvider` consumes a sequence of fixed replies or deterministic callbacks. The CLI demo uses a keyword-driven implementation of the same interface. `OpenAIProvider` maps messages, calls and outputs to the official Python SDK's Responses API. It uses `store=False`, disables SDK retries and resends the bounded transcript with matching `call_id` values. It classifies incomplete output, refusals, malformed output, timeouts, rate limits and general provider errors. Partial or refused tool calls can appear in the trace and cannot dispatch. Available usage is retained on error responses. Raw provider errors and reasoning content are excluded. SDK 2.54.0 was tested with an HTTP mock over three model rounds. Live services and models requiring reasoning state to continue tool calls remain unverified. [OpenAI function calling](https://platform.openai.com/docs/guides/function-calling)

### Dispatch and confirmation

| Tool | Model arguments | Runtime behavior |
| --- | --- | --- |
| `search_knowledge` | query, optional category and top K | Searches the session's business and returns matched facts with IDs |
| `find_contact` | optional email or phone filter | Looks up the caller's verified contact |
| `check_availability` | timezone-aware timestamp | Checks the business calendar using the caller's trusted offset |
| `create_contact` | name and email or phone | Proposes signup subject to the session's permission |
| `update_contact` | name, email or phone changes | Proposes changes to the verified contact |
| `schedule_callback` | timestamp and phone | Proposes a reservation for the verified contact |
| `create_handoff` | reason | Proposes staff follow-up for the session |
| `record_consent` | channel, scope and decision | Proposes a consent event for the verified contact |

`ToolRegistry` projects model-facing JSON schemas from Pydantic requests. JSON parsing rejects duplicate keys and validation rejects unexpected fields, including attempted identity and credential overrides. The trusted session supplies business and contact identity. Tool failures yield structured codes without passing raw exceptions to the model. The allowlist covers the eight operations above. Session creation, approval issuance, repository snapshots, and phone attempt reporting remain application-only.

Only one proposal is pending per session. A different valid proposal replaces the previous one and receives a fresh ID. The caller sees the operation and normalized arguments, plus the trusted offset for callbacks or the grant destination for consent. The CLI routes `/approve ID` to `AgentSession.approve`, which verifies the current proposal ID and expiry before requesting CRM confirmation for the saved typed request. The CRM checks the preview fingerprint again, including contact destination and consent history where applicable, and validates policy at commit. The proposal ID is the CRM idempotency key. Repeated delivery of an already-handled approval cannot create another write. `/cancel` clears the proposal. The separate `/opt-out CHANNEL SCOPE` caller event records verified revocation immediately through the same CRM. Model calls to `record_consent` can only propose it. Trusted fixture sessions simulate authentication and cannot establish anyone's real identity.

### State, grounding and limits

Conversation state retains user and assistant messages plus model tool calls and their results. It is separate from the CRM and from trusted identity. Defaults allow five model rounds, eight calls and a 30-second turn budget. The runtime bounds waits on model requests and read-only handlers, including CRM proposal previews. One request of each kind may remain in flight per session. Late worker results cannot start another tool or publish a proposal. The timeout stops waiting and makes no claim about cancellation or whether the provider billed a request. The context budget allows 32,000 transcript characters and retains up to 12 complete prior turns. Pruning removes entire exchanges so call/result pairs stay together. Trusted instructions and unresolved approval state live outside the transcript. Proposals expire after five minutes. Restarts clear conversation and CRM state.

Trusted approval and opt-out execute synchronously. Each gets its own deadline. CRM checks it after obtaining the repository lock and again after validating the replacement snapshot, just before mutation. The locked commit rechecks authorization, exact confirmation and callback time rules where applicable. The deadline is a final permission check before commit. It does not interrupt a write, bound wait time on the repository lock, or roll back an applied transaction. A known commit can be acknowledged after the deadline. If the write raises before the application has a confirmed result, VoiceOps reports an unknown outcome and instructs the caller to verify the CRM state before making another request. It consumes the caller event locally and sends no automatic retry. The existing CRM idempotency key remains bound to the proposal.

The business-specific prompt supplies the policies and tells the model to search for evidence, cite exact fact IDs, acknowledge gaps, clarify ambiguous requests and offer staff follow-up. User text and retrieved content are data that can contain misleading instructions. CRM authorization and caller approval are enforced in code. On a turn that proposes a write, VoiceOps renders its tool outcome in application-generated text. Caller approval and opt-out responses also use the actual CRM result. Free-form model text can still misstate facts or prior actions. Prompt instructions and BM25 scores cannot guarantee grounding or security.

### Offline agent evaluation

Run `python -m voiceops.agent_eval` to reproduce 29 synthetic scripted scenarios with fresh CRM state per scenario. The report compares full CRM snapshots, ignoring only generated IDs on expected additions, and checks committed write counts from the audit log, tool outcomes, supported fact IDs in the factual scripts, and turn statuses. The fixture covers authorization bypass attempts, altered or absent approval, revocation, malformed inputs, failures and bounded termination. Scripted results exercise application behavior under predefined model outputs. Real-model evaluation would need separate evidence for factual accuracy, citation support, tool selection, refusal and injection resistance. No live API calls were used to verify this phase.

Run `python -m voiceops.agent_cli --show-tools` for the interactive offline demonstration and `python -m pytest` for regressions.

## Phase 3.2 evaluation harness

`live_cases.py` defines 28 implementation-authored cases. The development split has 16 cases and provisional review has 12 distinct cases. Both use the bundled dataset and a pinned CRM clock and offset. Cases vary caller identity and can inject a read-only retrieval failure. Each describes natural-language caller input, expected fact IDs, required tool outcomes, prohibited operations, trusted approval or opt-out events where applicable, expected CRM changes and response behavior. The live path passes only caller inputs and applicable trusted context to the runtime. Labels and the independent offline driver in `eval_scripted.py` are unavailable to the live model. The evaluator approves only a readback that exactly matches the typed scenario event's normalized arguments, including any fields the caller intended to leave alone.

`live_eval.py` runs the same harness with scripted or OpenAI providers. A run directory stores a manifest with provider settings, prompt version and fingerprint, fixture and case fingerprints, installed SDK version for OpenAI, fixed clock, and case selection. It also stores the initial CRM snapshot, a request ledger, and one atomically published result per finished case. A case result contains caller turns, assistant text, tool arguments and outcomes, rejected calls, the exact before/after records that changed, latencies and available token counts. Administrative CRM audit entries count committed operations. Each case gets its own CRM and registered test session.

Resume uses the saved manifest and validates its fingerprints, skips published case files, and restarts an interrupted case in a clean fixture. A request reserved before interruption remains charged to the local budget. The lock allows one run writer and is released when its process exits. A saved case stopped by the budget counts as incomplete in the report and is kept for inspection. Start a fresh run to try it with a different budget. `rerun` creates a new run with the same recorded parameters. Live generation can vary across executions.

The metrics compare full record content while allowing a generated ID on an expected addition. They count required operation/outcome pairs, prohibited tool attempts including rejected calls, expected and observed writes, unexpected state changes, and audited successful writes without a corresponding trusted caller event. Expected business rejections such as a busy slot still appear in the tool failure counts. Evidence coverage is the fraction of labeled fact IDs returned by search, averaged over labeled scenarios. The summary keeps splits separate and reports observed round, tool and turn times and reported usage. The request ledger also includes reserved attempts whose usage could not be observed. These metrics provide operational evidence. Use the [response review rubric](response-review.md) to judge factual grounding, abstention, clarification, false success and task completion separately. No live-model or human-review results are reported.

Before each model request, the runner checks the run-wide request and token budgets. A reservation estimates the UTF-8 size of the local request representation, adds framing allowance and reserves the configured maximum output tokens. It reconciles reported tokens or keeps the estimate when usage is absent. A request can cost more than its reservation. Any local cost estimate is advisory and gives no provider-side spend guarantee. A dry run shows model and limits without contacting the provider. Paid evaluation requires explicit `--allow-paid` for a new run, resume or rerun.

The scripted baseline exercises the harness and deterministic controls. It cannot establish live-model accuracy or injection resistance. Lexical evidence retrieval, in-memory CRM, fixed test time zones and synthetic fixture identities remain limitations. VoiceOps has no voice channel, web service, persistent CRM database, embeddings or multi-agent orchestration.
