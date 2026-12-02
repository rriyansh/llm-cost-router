# 💸 llm-cost-router

A beginner-friendly Python project that cuts LLM API costs by being smart about every prompt.

It checks a local semantic cache first. On a miss it sends simple questions to a fast, cheap model and complex questions to a heavy reasoning model. A Streamlit dashboard tracks how much money you saved.

## What is new in V2

- Three-tab Streamlit UI: Chat, Dashboard, Guide
- Built-in step-by-step guide, example prompts and a "Why this route?" explanation
- Sidebar controls: routing mode, cache on/off, similarity threshold, setup status
- Persistent statistics and a cache viewer
- Optional FastAPI endpoint with token authentication
- Security hardening: input validation, rate limiting, secret redaction, sensitive-data detection, safe file writes, https-only model URLs, cache expiry and size limit
- Retry with backoff for temporary API errors
- Unit tests

## Project structure

```
llm-cost-router/
├── app.py
├── api.py
├── guide.md
├── requirements.txt
├── .env.example
├── .gitignore
├── .streamlit/config.toml
├── src/
│   ├── cache.py
│   ├── config.py
│   ├── embedder.py
│   ├── llm_client.py
│   ├── router.py
│   ├── security.py
│   ├── service.py
│   ├── stats.py
│   └── storage.py
└── tests/
    ├── test_api.py
    └── test_core.py
```

## Quick start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

On Windows use `venv\Scripts\activate` and `copy .env.example .env`.

Add your API keys to `.env` before running. Open the Guide tab in the app for the full walkthrough.

## Run the API (optional)

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Set a long random `API_ACCESS_TOKEN` in `.env` first. See the Guide tab for a curl example.

## Run the tests

```bash
python -m unittest discover -s tests -t .
```

## Tech stack

Python, sentence-transformers, NumPy, Streamlit, FastAPI, requests, python-dotenv, pandas

## License

Choose a license (MIT is a good default) and add a LICENSE file.
