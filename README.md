# VoiceOps

VoiceOps Phase 1.1 is a local command-line application that validates business data for small-business enquiries and lead follow-up. It checks JSON records and their relationships and reports validated counts. Voice conversations, AI agents and automated follow-up are outside this release.

The demonstration uses Lantern Ridge Rooftop Solar, a fictional installer. Every bundled fact, policy, contact and activity record is synthetic.

## Run on Windows

From the repository root in PowerShell, use Python 3.11.9 to create the virtual environment. If the workspace already has a Python 3.11.9 virtual environment at `.venv`, start with the version check.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m voiceops
```

Python and the CLI can run directly from the virtual environment without activating it. Dependency installation may need access to PyPI. Once installed, the tests and demonstration run offline and require no API keys.

The demo prints counts for 1 business, 9 knowledge facts, 10 business policies, 10 contacts, 1 callback, 1 consent record and 1 handoff. Pass a path to validate another UTF-8 JSON snapshot. Invalid data produces an error and exit code 1.

```powershell
.\.venv\Scripts\voiceops.exe src/voiceops/data/rooftop_solar.json
```

See [the architecture guide](docs/architecture.md) for the record schemas and validation rules.
