# VoiceOps

VoiceOps Phase 2.1 adds offline knowledge search and retrieval evaluation to the local dataset validator and in-memory CRM. Search ranks business facts with BM25 and returns stable source IDs. The benchmark compares BM25 with keyword overlap on the same synthetic questions. Voice conversations, AI agents and outbound calling are outside this release.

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
```

Python and the CLI can run directly from the virtual environment without activating it. Dependency installation may need access to PyPI. Once installed, the tests and demonstration run offline and require no API keys.

The dataset command prints counts for 1 business, 9 knowledge facts, 10 business policies, 10 contacts, 1 callback, 1 consent record and 1 handoff. Pass a path to validate another UTF-8 JSON snapshot. Invalid data produces an error and exit code 1.

```powershell
.\.venv\Scripts\voiceops.exe src/voiceops/data/rooftop_solar.json
```

The CRM demo uses a fixed clock and a trusted test session to confirm and book a callback, reject access to another contact, and show how an opt-out changes outbound eligibility. It prints before and after counts. The fixture represents an application that has already established caller identity. CRM state lives only within the demo process.

The retrieval demo prints ranked facts, scores and source IDs. Use `--category` to search within `service`, `eligibility`, `process` or `support`. Scores rank candidates and have no calibrated confidence meaning.

The evaluation command uses nine fact chunks and 36 implementation-authored questions. It writes deterministic rankings and metrics to `outputs/retrieval-evaluation/rankings.json` and variable indexing and query timings to `outputs/retrieval-evaluation/timing.json`. Use `--output-dir` to redirect both reports. The development and provisional review splits are synthetic fixtures and have no independent human judgments.

See [the architecture guide](docs/architecture.md) for the record schemas, service boundaries, benchmark results and limitations.
