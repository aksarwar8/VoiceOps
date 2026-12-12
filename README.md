# VoiceOps

VoiceOps Phase 1.2 adds an in-memory CRM service to the local business dataset validator. It models enquiries and lead follow-up with trusted session identity, action-specific confirmation, callback availability, and consent checks. Both command-line demos run offline. Voice conversations, AI agents and outbound calling are outside this release.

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
```

Python and the CLI can run directly from the virtual environment without activating it. Dependency installation may need access to PyPI. Once installed, the tests and demonstration run offline and require no API keys.

The dataset command prints counts for 1 business, 9 knowledge facts, 10 business policies, 10 contacts, 1 callback, 1 consent record and 1 handoff. Pass a path to validate another UTF-8 JSON snapshot. Invalid data produces an error and exit code 1.

```powershell
.\.venv\Scripts\voiceops.exe src/voiceops/data/rooftop_solar.json
```

The CRM demo uses a fixed clock and a trusted test session to confirm and book a callback, reject access to another contact, and show how an opt-out changes outbound eligibility. It prints before and after counts. The fixture represents an application that has already established caller identity. CRM state lives only within the demo process.

See [the architecture guide](docs/architecture.md) for the record schemas, service interfaces, safety rules and limitations.
