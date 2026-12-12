# Contributing to LLM Cost Router

Use Python 3.12 and create a virtual environment. The project tests exercise the router, cache, statistics and FastAPI endpoints with synthetic data and injected provider responses. They do not require API keys, model weights, or a network service.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m compileall -q src tests api.py app.py
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. Use the [README](README.md) to install full runtime dependencies and test with an actual provider separately.

Keep each pull request focused. Include a description of the behavior before and after the change and list the tests you ran. Add regression coverage for new behavior. Use synthetic prompts and dummy identifiers; do not commit `.env`, dataset contents, real API keys, or copied provider responses. See `.env.example` for supported settings.
