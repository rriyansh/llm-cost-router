## Welcome to LLM Cost Router

This app can reduce model calls and shorten fast-tier answers. For every prompt it does three things:

1. **Checks the cache.** An eligible exact repeat reuses the response without calling a provider. Similar-wording reuse is opt-in.
2. **Picks a model.** Easy questions go to a fast and cheap model. Hard questions go to a powerful and more expensive model.
3. **Tracks your savings.** The Dashboard shows provider attempts, reported tokens, and estimated savings against a heavy-only baseline.

---

## First-time setup (5 steps)

1. Install Python 3.10 or newer.
2. Open a terminal in the project folder and create a virtual environment.
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - Mac or Linux: `python3 -m venv venv` then `source venv/bin/activate`
3. Install the libraries: `pip install -r requirements.txt`
4. Copy `.env.example` to a new file named `.env`, then paste your API key into `FAST_API_KEY` and `HEAVY_API_KEY`. A free key from Groq works for both. Any OpenAI-compatible provider also works.
5. Start the app: `streamlit run app.py`

The first request needing semantic classification can download an embedding model (about 90 MB). Embeddings run on your device, but uncached prompts still go to the configured model endpoint. Explicitly selecting a tier or reusing an exact match bypasses the embedding model.

Check the **Setup status** section in the sidebar. Two green boxes mean you are ready.

---

## How to use the Chat tab

1. Click one of the four **example buttons**, or type your own prompt.
2. Press **Send**.
3. Read the colored banner above the answer:
   - ⚡ **Cache Hit** means no model was called and the cost was zero.
   - 🚀 **Routed to Fast Model** means the question looked simple.
   - 🧠 **Routed to Heavy Model** means the question looked complex.
4. Open **Why this route?** to see exactly how the decision was made.

### A 2-minute test

| Step | What to do | What you should see |
|------|-----------|---------------------|
| 1 | Click example 1 and Send | Fast model |
| 2 | Click example 1 and Send again | Cache Hit with similarity near 1.00 |
| 3 | Click example 2 and Send | Often a Cache Hit, because the meaning is the same. If not, lower the threshold slider a little |
| 4 | Click example 3 and Send | Heavy model |
| 5 | Open the Dashboard tab | Your savings and hit rate |

---

## The sidebar settings

| Setting | What it does |
|---------|--------------|
| Routing mode | Auto lets the router decide. The other two force one model. |
| Reuse cached answers | Turn off to bypass the cache. Forced routes always bypass it. |
| Also match similar wording | Off by default. Enable only for a suitable workload; similar prompts may need different answers. |
| Cache similarity threshold | Only used if similar-wording reuse is enabled. Even high similarity can return the wrong answer. |
| Clear cache | Deletes all saved answers. You must tick the box first. |

---

## How the savings are calculated

The app compares configured-price estimates against a hypothetical all-heavy path. It does not read your bill or claim actual dollar savings.

- Cache hit: you save the full heavy-model cost.
- Fast model: you save the price difference between heavy and fast.
- Heavy model: you save nothing.

Prices come from your `.env` file. Update them when your provider changes its prices.

---

## How the router decides

It adds up points. A score of 2 or more means complex.

- Long prompts add points. Very short prompts remove a point.
- Words like explain, compare, design, analyze, debug add points.
- Code blocks and multiple questions add points.
- Starting with what is, who is, or define removes a point.
- The meaning of your prompt is compared with example simple and complex questions.

The router is simple on purpose. If it picks the wrong model for your use case, edit the lists in `src/router.py`.

---

## Security features

- Your API keys stay in `.env` and are never shown in the app or saved in any data file.
- Keys are removed from error messages before they are shown.
- Prompts that look like they contain emails, card numbers, passwords or API keys bypass the cache, but are still sent to the configured provider on a request.
- Prompts are cleaned and limited to 4000 characters.
- A rate limit allows 20 requests per minute.
- Only https model URLs are allowed (plain http only for localhost).
- Cached answers expire after 7 days and the cache keeps at most 500 items.
- Data files are written safely so a crash cannot corrupt them.
- The Streamlit server only listens on your own computer.
- Images inside model answers are blocked so they cannot leak information.

Never commit your `.env` file or the `data` folder to GitHub. The included `.gitignore` already protects them.

---

## Optional: use it as an API

You can call the router from your own programs.

1. Create a long random token: `python -c "import secrets; print(secrets.token_urlsafe(32))"`
2. Put it in `.env` as `API_ACCESS_TOKEN`.
3. Start the server: `uvicorn api:app --host 127.0.0.1 --port 8000`
4. Send a request:

```
curl -X POST http://127.0.0.1:8000/v1/route -H "Authorization: Bearer YOUR_TOKEN" -H "Content-Type: application/json" -d '{"prompt": "What is the capital of France?"}'
```

Other endpoints: `GET /health` and `GET /v1/stats`. Interactive docs are at `http://127.0.0.1:8000/docs`.

Tip: run the Streamlit app and the API one at a time, because they both write to the same data files.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| API key missing | Check `.env` is in the project root and you restarted the app. |
| API key was rejected | The key is wrong or expired. Create a new one. |
| Too many requests | Wait a few seconds. The limit protects your wallet. |
| Model not found error | Update `FAST_MODEL` or `HEAVY_MODEL` in `.env`. Providers rename models often. |
| Slow first start | The embedding model is downloading. This happens only once. |
| Wrong answer from cache | Raise the threshold or press Clear cache. |
| Using a local server such as Ollama | Set the base URL to `http://localhost:11434/v1` and put any word as the key. |

---

## Good to know

- The router keyword lists are in English. Other languages still work, but the routing relies more on meaning.
- Cache hits count as zero provider tokens. For provider calls, reported counts are tracked separately from local estimates used when a provider omits usage.
- Keep a close eye on provider prices. Estimated savings are only as accurate as the prices in `.env`.
