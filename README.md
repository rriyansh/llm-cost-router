# LLM Cost Router: semantic caching and model routing

A Python LLM request router that checks a local semantic cache before paying for a model call. On a cache miss, it sends simpler prompts to a fast model and more demanding prompts to a reasoning model. Try the routing decisions in Streamlit or call the FastAPI endpoint from a local client.

[Portfolio case study and motion preview](https://iamreyansh.online/projects/llm-cost-router) · [Detailed setup guide](guide.md)

## Architecture preview

![Validated requests enter the semantic cache. A hit reuses an answer; a miss or bypass selects the fast or heavy model.](docs/architecture.svg)

<details>
<summary>Expand the detailed workflow diagram</summary>

```mermaid
flowchart TD
    A["Streamlit or FastAPI request"] --> B["Validate prompt and rate limit"]
    B --> C["Create local embedding"]
    C --> D{"Caching enabled and eligible match?"}
    D -->|"Yes"| E["Reuse cached response"]
    D -->|"No or bypassed"| F["Classify or honor route override"]
    F -->|"simple"| G["Fast endpoint"]
    F -->|"complex"| H["Heavy endpoint"]
    G --> I["Persist eligible cache entry"]
    H --> I
    I --> J["Return answer, route, and estimated usage"]
    E --> J
```

</details>

## How does the router decide?

1. Validate the prompt and apply the rate limit.
2. Embed the prompt locally with Sentence Transformers. If the cache is enabled and has a sufficiently similar prior response, reuse it.
3. On a miss, classify the prompt or use the caller's explicit route override. Send the prompt to the configured fast or reasoning endpoint.
4. Report the selected route, similarity, elapsed time, token counts and estimated spend. Persist eligible cache entries and aggregate statistics locally.

The router uses semantic similarity to decide when answers are reusable. Similar prompts can differ in a critical detail, so turn the cache off for dynamic, personal, or high-stakes questions. Dashboard savings are estimates based on configured prices and token counts, not verified provider invoices or a benchmark. Cache storage is local; a cache miss sends the prompt to the model provider you configure. Do not expose this as a public multi-user gateway without reviewing data isolation, authentication and rate limits.

## Quick start

Use Python 3.12 (the CI runtime). The local embedding model can download on first use; live Fast and Heavy requests need the endpoints and credentials you configure.

```bash
git clone https://github.com/rriyansh/llm-cost-router.git
cd llm-cost-router
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
python -m streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate` and copy `.env.example` only if you don't already have a configuration. Configure both model endpoints, model names and API keys in your local environment before trying live model routing. Set the price inputs for your model contracts if you want meaningful estimates. Never commit real credentials.

Before sending a live request, verify that both model endpoints and model names are correct. To check the routing and cache logic without provider credentials or embedding downloads, run the [offline tests](#project-map-and-tests) instead.

## Use the API

Start `python -m uvicorn api:app --host 127.0.0.1 --port 8000` after setting a long, randomly generated `API_ACCESS_TOKEN`. Keep the server bound to localhost for local testing.

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Check whether the API process responds; this does not check model connectivity. |
| `POST /v1/route` | Send a JSON prompt with optional `force_route` and `use_cache`; requires a bearer token. |
| `GET /v1/stats` | Read aggregate routing and estimated spend; requires a bearer token. |

## Preview one request locally

Start the API as shown above and put the same configured token in the current terminal's `API_ACCESS_TOKEN` environment variable. Use a non-sensitive prompt on a test account: this request disables the cache and can incur a provider charge.

```bash
curl --fail-with-body --silent --show-error \
  http://127.0.0.1:8000/v1/route \
  -H "Authorization: Bearer ${API_ACCESS_TOKEN:?Set your test API token}" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain semantic caching in one sentence.","force_route":"simple","use_cache":false}'
```

Inspect `route`, `model`, `latency`, `spent`, and the token counters in the response. A route override selects the model only when the provider is called: it does not override an enabled cache hit.

## Project map and tests

| Path | What it contains |
| --- | --- |
| [`app.py`](app.py) | Streamlit chat, dashboard, cache viewer and guide |
| [`api.py`](api.py) | FastAPI request/response types and token gate |
| [`src/router.py`](src/router.py) | Prompt classification |
| [`src/cache.py`](src/cache.py) | Embedding similarity cache, expiry and capacity |
| [`src/service.py`](src/service.py) | Routing, validation, cache and metrics orchestration |
| [`tests/`](tests) | Unit and API test source |

Run the same credential-free checks as [GitHub Actions](.github/workflows/ci.yml):

```sh
python -m pip install -r requirements-test.txt
python -m compileall -q src tests api.py app.py
python -m unittest discover -s tests -v
```

CI also imports the ASGI app and verifies that the public health endpoint responds. The linked portfolio preview illustrates behavior; neither that animation nor these tests verify live provider savings, performance, or deployment.

**Stack:** Python, FastAPI, Streamlit, Sentence Transformers, NumPy and Pydantic. There is no standalone license file in this checkout.
