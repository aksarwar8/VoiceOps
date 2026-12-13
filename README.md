# VoiceOps

VoiceOps Phase 3.2 adds a live-model evaluation harness and stronger deadline handling to the single-agent text runtime. The agent can look up evidence, check availability and propose CRM changes. The default interactive and evaluation providers are scripted and run offline.

The demonstration uses Lantern Ridge Rooftop Solar, a fictional installer. Every bundled fact, policy, contact and activity record is synthetic.

## Run on Windows

From the repository root in PowerShell, use Python 3.11.9 to create the virtual environment. If the workspace already has a Python 3.11.9 virtual environment at `.venv`, start with the version check.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m voiceops
.\.venv\Scripts\python.exe -m voiceops.crm_demo
.\.venv\Scripts\python.exe -m voiceops.retrieval_demo business-lantern-ridge 'Is battery storage an option during design review?' --top-k 3
.\.venv\Scripts\python.exe -m voiceops.retrieval_eval
.\.venv\Scripts\python.exe -m voiceops.agent_cli --show-tools
.\.venv\Scripts\python.exe -m voiceops.agent_eval
.\.venv\Scripts\python.exe -m voiceops.live_eval run --provider scripted
```

Python and the CLI can run directly from the virtual environment without activating it. Dependency installation may need access to PyPI. Once installed, the tests and demonstration run offline and require no API keys.

The dataset command prints counts for 1 business, 9 knowledge facts, 10 business policies, 10 contacts, 1 callback, 1 consent record and 1 handoff. Pass a path to validate another UTF-8 JSON snapshot. Invalid data produces an error and exit code 1.

```powershell
.\.venv\Scripts\voiceops.exe src/voiceops/data/rooftop_solar.json
```

The CRM demo uses a fixed clock and a trusted test session to confirm and book a callback, reject access to another contact, and show how an opt-out changes outbound eligibility. It prints before and after counts. CRM state lives only within the demo process.

The retrieval demo prints ranked facts, scores and source IDs. Use `--category` to search within `service`, `eligibility`, `process` or `support`. Scores rank candidates and have no calibrated confidence meaning.

The evaluation command uses nine fact chunks and 36 implementation-authored questions. It writes deterministic rankings and metrics to `outputs/retrieval-evaluation/rankings.json` and variable indexing and query timings to `outputs/retrieval-evaluation/timing.json`. Use `--output-dir` to redirect both reports. The development and provisional review splits are synthetic fixtures and have no independent human judgments.

## Text agent

1. Enter `search battery storage` for a sourced answer. The result includes `[fact-battery-option]`.
2. Enter `demo availability` to check the fixture calendar, then `demo callback` to propose an appointment. The CLI displays the operation, the normalized UTC time and phone, and the trusted local offset.
3. Review the displayed fields. Enter the printed `/approve ID` command to authorize that proposal, or use `/cancel` to clear it. Ordinary chat such as “I approve” has no authority.
4. Enter `/opt-out phone callback` to record a verified callback opt-out, then `/exit` to leave.

The default fixture uses one fictional business and a verified test contact. Select fixtures with `--business BUSINESS_ID`, `--test-contact CONTACT_ID` or `--anonymous`. Use `--dataset PATH` for another synthetic snapshot and `--utc-offset MINUTES` to set the fixture's local offset. **Trusted test identity simulates an authenticated caller. Anyone running this CLI can select a fixture identity. Use synthetic data only.** Tool traces can contain synthetic contact details.

For the optional OpenAI mode, install `.[dev,openai]`, set `OPENAI_API_KEY` and `VOICEOPS_OPENAI_MODEL` in the shell, then explicitly run `python -m voiceops.agent_cli --provider openai`. Choose a Responses API model available to your account that supports function calling. This mode sends conversation and tool data to OpenAI and can incur charges. `VOICEOPS_OPENAI_TIMEOUT` defaults to 20 seconds and `VOICEOPS_OPENAI_MAX_OUTPUT_TOKENS` defaults to 800. VoiceOps reads environment variables directly.

`python -m voiceops.agent_eval` prints per-case outcomes, exact CRM snapshot checks and completion statuses for 29 synthetic scripted scenarios. The scripts test dispatch and safety controls. They provide no measurement of real model accuracy, grounding or resistance to injection.

## Live-model evaluation

The Phase 3.2 suite has 28 implementation-authored scenarios, with 16 in development and 12 in provisional review. The harness uses a fresh synthetic CRM and caller session for each case. The same caller messages and trusted events are used with either provider. In OpenAI mode the model chooses its own tools. Run the scripted version and inspect its output with these PowerShell commands.

```powershell
.\.venv\Scripts\python.exe -m voiceops.live_eval run --provider scripted
.\.venv\Scripts\python.exe -m voiceops.live_eval inspect 'outputs/live-evaluation/<run-id>'
.\.venv\Scripts\python.exe -m voiceops.live_eval inspect 'outputs/live-evaluation/<run-id>' --scenario battery-line-item
```

Set `VOICEOPS_OPENAI_MODEL` to an available Responses API model that supports stateless function calling. The dry run prints the chosen scenario, model and limits without constructing a client or requiring a key.

```powershell
.\.venv\Scripts\python.exe -m voiceops.live_eval run --provider openai --dry-run --split development --scenario battery-line-item --max-scenarios 1 --max-rounds 3 --max-requests 3 --max-tokens 25000
```

Install `.[dev,openai]` and set `OPENAI_API_KEY` before intentionally running the paid smoke test or small batch. Only the following commands opt in to paid evaluation.

```powershell
# Paid smoke test
.\.venv\Scripts\python.exe -m voiceops.live_eval run --provider openai --allow-paid --split development --scenario battery-line-item --max-scenarios 1 --max-rounds 3 --max-requests 3 --max-tokens 25000
# Paid provisional review batch covering facts, scheduling and a busy slot
.\.venv\Scripts\python.exe -m voiceops.live_eval run --provider openai --allow-paid --split provisional-review --scenario two-part-process --scenario replace-explicit-time --scenario occupied-slot --max-scenarios 3 --max-rounds 3 --max-requests 12 --max-tokens 85000
# Explicit interactive OpenAI mode with synthetic caller data
.\.venv\Scripts\python.exe -m voiceops.agent_cli --provider openai --show-tools
```

`resume DIRECTORY` skips saved cases and restarts an interrupted case using a fresh CRM. Prior request reservations still count. `rerun DIRECTORY` uses the saved settings and scenarios in a fresh run with a new budget and run ID. Both commands require `--allow-paid` for saved OpenAI runs. Use the printed run directory in place of `<run-id>`. Results include model calls and tool arguments, so use synthetic data only.

Token budgeting reserves estimated input plus the maximum output tokens before dispatch and reconciles provider usage when available. Local token estimates and any cost derived from them do not guarantee a provider-side spending cap. No paid evaluation has been run for this release. Use the [response review rubric](docs/response-review.md) for factual grounding, abstention, clarification, false success and overall completion.

See [the architecture guide](docs/architecture.md) for provider and tool interfaces, confirmation, context limits, and retrieval and agent evaluation.
