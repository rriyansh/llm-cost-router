# LLM Cost Router: live model routing and usage tracking

A local Python router that skips repeat provider calls, routes clear quick tasks to a smaller capped model, and publishes the route decision before generation. Streamlit and FastAPI report provider token counts separately from estimates.

[Portfolio case study and motion preview](https://iamreyansh.online/projects/llm-cost-router) · [Detailed setup guide](guide.md)

## Technology stack

| Layer | Implementation |
| --- | --- |
| Interfaces | Python 3.12, Streamlit and FastAPI/Uvicorn. Streamlit calls the router in process; the standalone HTTP API exposes its own authenticated routes. |
| Routing and reuse | [The routing service](src/service.py) combines exact-cache checks and fast/heavy model selection. Sentence Transformers and NumPy support local embeddings; semantic cache reuse is opt-in. |
| Persistence | [The cache](src/cache.py) and usage statistics use local JSON stores. The app assumes one trusted operator; do not run both interfaces concurrently in the same checkout. |
| Model calls | You supply the fast and heavy endpoints and credentials. The selected endpoint receives uncached prompts on live calls; provider-reported tokens are distinguished from estimates. |

See [Python dependencies](requirements.txt) for the runtime installation.

## Architecture preview

![Validated requests check an exact cache first. A hit reuses an answer; a miss or bypass selects the fast or heavy model.](docs/architecture.svg)

<details>
<summary>Expand the detailed workflow diagram</summary>

```mermaid
flowchart TD
    A["Streamlit or FastAPI request"] --> B["Validate prompt and rate limit"]
    B --> D{"Exact cache hit, or opt-in semantic hit?"}
    D -->|"Yes"| E["Reuse cached response"]
    D -->|"No or bypassed"| F["Classify or honor route override"]
    F --> K["Emit the selected route"]
    K -->|"simple"| G["Fast endpoint with output cap"]
    K -->|"complex"| H["Heavy endpoint"]
    G --> I["Persist eligible cache entry"]
    H --> I
    I --> J["Answer, measured usage when available, and priced estimate"]
    E --> J
```

</details>

## How does the router decide?

1. Validate the prompt and apply the rate limit.
2. Check unexpired exact text under the current endpoint/model/output-limit profile. Exact hits skip both embeddings and provider calls. Semantic reuse is off unless explicitly enabled; similar wordings can ask for different answers.
3. On a miss, classify using prompt signals and a local embedding. Obvious quick tasks can use the fast tier; specialist, long or ambiguous prompts stay on the stronger tier. A forced route skips cache reads and writes and honors the selected provider.
4. Emit the route decision, then call the provider. Report provider attempts, token usage source, and estimated cost. Do not store likely sensitive prompts or answers, or responses cut off by the provider's output cap.

The cache assumes a single trusted operator. Do not put it in front of multiple customers without tenant isolation and a separate authentication design. Sensitive-data detection is best-effort and does not prevent the configured provider from seeing a prompt on a cache miss. For changing or private answers send `use_cache:false`, even on exact matches.

Set `FAST_OUTPUT_TOKEN_LIMIT` (default 192) and `HEAVY_OUTPUT_TOKEN_LIMIT` (default 0, provider default). The existing `OUTPUT_TOKEN_LIMIT` applies when no tier-specific override is set. A length-limited response is flagged and not cached; it is not silently upgraded/replayed.

## Quickstart & Run Commands

```bash
git clone https://github.com/rriyansh/llm-cost-router.git && cd llm-cost-router
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
# Pick one interface for this checkout; stop it before starting the other.
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501/. For API instead, run `python -m uvicorn api:app --host 127.0.0.1 --port 8000` and check `curl --fail --silent --show-error http://127.0.0.1:8000/health`. Protected routes need a non-placeholder random `API_ACCESS_TOKEN`; live inference needs the model endpoint credentials in `.env.example`. The Streamlit UI calls the router in-process, not the HTTP API. Both processes write the same local JSON stores, so do not run them concurrently in a single checkout.

The Streamlit Dashboard shows the last 10 successful requests in the current browser session, newest first, with routing, latency, and estimated cost. It does not store prompt text in the recent-requests list. **Clear recent requests** leaves the cache, saved statistics, and current chat response intact.

## Quick start

Use Python 3.12 (the CI runtime). The local embedding model loads lazily on the first request that needs semantic classification. Starting the service, reading metrics, reusing an exact cached answer, and routing explicitly do not require it. Live provider requests still need the endpoints and credentials you configure.

Cache and statistics snapshots in `data/` are best-effort. Keep that directory
writable to retain updates across restarts. If a snapshot cannot be written,
the router continues with its in-memory state.

On Windows, activate with `.venv\Scripts\activate` and copy `.env.example` only if you don't already have a configuration. Configure both model endpoints, model names and API keys in your local environment before trying live model routing. Set the price inputs for your model contracts if you want meaningful estimates. Never commit real credentials.

Before sending a live request, verify that both model endpoints and model names are correct. To check the routing and cache logic without provider credentials or embedding downloads, run the [offline tests](#project-map-and-tests) instead.

## Use the API

Start `python -m uvicorn api:app --host 127.0.0.1 --port 8000` after setting a long, randomly generated `API_ACCESS_TOKEN`. Keep the server bound to localhost for local testing.

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Check whether the API process responds; this does not check model connectivity. |
| `POST /v1/route` | Send a JSON prompt with optional `force_route` and `use_cache`; requires a bearer token. |
| `POST /v1/route/stream` | Same request, with server-sent `decision` followed by `result` or `route_error`. The decision arrives before the provider answer, not a token-by-token stream. |
| `GET /v1/stats` | Read provider attempts, reported tokens, estimated spend and routing totals; requires a bearer token. |

### Verify each layer before sending a provider request

1. Call `GET /health` first. This confirms the API process responds, not that
   either configured model can authenticate or generate.
2. Run the offline tests below to check the bearer-token gate, exact cache
   reuse, and the order of streaming events with a fixture. This does not
   consume provider tokens or validate provider credentials.
3. Only then try a non-sensitive live prompt. Compare the route event with the
   final result or `route_error`: the early decision tells you which tier was
   selected, not whether the provider accepted or completed the request.

## Preview one request locally

Start the API as shown above and put the same configured token in the current terminal's `API_ACCESS_TOKEN` environment variable. Use a non-sensitive prompt on a test account: this request disables the cache and can incur a provider charge.

```bash
curl --fail-with-body --silent --show-error \
  http://127.0.0.1:8000/v1/route \
  -H "Authorization: Bearer ${API_ACCESS_TOKEN:?Set your test API token}" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain semantic caching in one sentence.","force_route":"simple","use_cache":false}'
```

To see the streaming contract, use the same test token and a non-sensitive prompt. This example can also make a live provider request:

```bash
curl --no-buffer --fail-with-body --silent --show-error \
  http://127.0.0.1:8000/v1/route/stream \
  -H "Authorization: Bearer ${API_ACCESS_TOKEN:?Set your test API token}" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain semantic caching in one sentence.","force_route":"simple","use_cache":false}'
```

Watch for `event: decision`, then `event: result` or `event: route_error`. A streaming request can open with HTTP 200 and still finish with `route_error`; consumers must check the final event. A JSON request may set `semantic_threshold` from 0.90–1.00 to opt into approximate reuse. Observe `provider_attempts`, `reported_input_tokens`, `reported_output_tokens`, and `usage_source`: `provider`, `mixed`, `estimated`, or `none` (cache hit). A cache hit consumes zero provider tokens; unavailable provider counts are not added to the reported totals.

Costs use configured prices. Savings compare against an estimated all-heavy path; neither number is a bill. Retries count as attempts. Connection timeouts and eligible HTTP responses can be retried. Read timeouts and ambiguous disconnects are not automatically retried because the provider may already have accepted the generation request. Any unreported token usage remains unknown. Failed completions that include valid usage (for example, an empty answer after exhausting the output budget) still contribute their reported tokens and configured-price cost to totals. Stats expose `failed_reported_usage_calls` separately; missing failed counts and unreported retry usage are left unknown. No failed response is cached or counted as a completed route.

### Reproducible usage comparison

The automated fixture uses eight identical lookups plus one complex request. Always-heavy/no cache makes **9 provider attempts and uses 1,170 fixture-reported tokens**. Automatic routing and exact cache reuse make **2 provider attempts and use 180 fixture-reported tokens** in that same scripted workload. This measures the local router's behavior with a deterministic provider fixture, not real provider spending, accuracy, or a general savings rate.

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
