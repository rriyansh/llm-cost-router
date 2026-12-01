import time

import streamlit as st

from src.cache import SemanticCache
from src.llm_client import calculate_saved, call_llm, estimate_tokens
from src.router import QueryRouter

st.set_page_config(page_title="LLM Cost Router", page_icon="💸")

LABELS = {
    "cache": "Cache Hit",
    "simple": "Routed to Fast Model",
    "complex": "Routed to Heavy Model",
}


@st.cache_resource
def load_components():
    cache = SemanticCache()
    router = QueryRouter(cache.embed)
    return cache, router


cache, router = load_components()

if "history" not in st.session_state:
    st.session_state.history = []
if "total_saved" not in st.session_state:
    st.session_state.total_saved = 0.0
if "cache_hits" not in st.session_state:
    st.session_state.cache_hits = 0
if "last_result" not in st.session_state:
    st.session_state.last_result = None

st.title("💸 LLM Cost Router")
st.write("Checks the cache first, then picks a cheap or a powerful model for you.")

prompt = st.text_area("Enter your prompt", height=120)
send_clicked = st.button("Send", type="primary")

if send_clicked:
    clean_prompt = prompt.strip()
    if clean_prompt == "":
        st.warning("Please type a prompt first.")
    else:
        error_message = ""
        route = ""
        response_text = ""
        model_name = "-"
        input_tokens = 0
        output_tokens = 0

        with st.spinner("Working on it..."):
            start_time = time.perf_counter()
            embedding = cache.embed(clean_prompt)
            cached_response, similarity = cache.search(embedding)

            if cached_response is not None:
                route = "cache"
                response_text = cached_response
                input_tokens = estimate_tokens(clean_prompt)
                output_tokens = estimate_tokens(cached_response)
            else:
                route, complexity_score = router.classify(clean_prompt, embedding)
                try:
                    result = call_llm(clean_prompt, route)
                    response_text = result["text"]
                    model_name = result["model"]
                    input_tokens = result["input_tokens"]
                    output_tokens = result["output_tokens"]
                    cache.add(clean_prompt, embedding, response_text)
                except Exception as error:
                    error_message = str(error)

            latency = time.perf_counter() - start_time

        if error_message != "":
            st.error(error_message)
        else:
            saved = calculate_saved(route, input_tokens, output_tokens)
            st.session_state.total_saved += saved
            if route == "cache":
                st.session_state.cache_hits += 1

            st.session_state.last_result = {
                "route": route,
                "label": LABELS[route],
                "model": model_name,
                "similarity": similarity,
                "latency": latency,
                "saved": saved,
                "response": response_text,
            }
            st.session_state.history.append(
                {
                    "Prompt": clean_prompt[:60],
                    "Result": LABELS[route],
                    "Latency (s)": f"{latency:.2f}",
                    "Saved ($)": f"{saved:.6f}",
                }
            )

last = st.session_state.last_result
if last is not None:
    if last["route"] == "cache":
        st.success(f"⚡ {last['label']} (similarity: {last['similarity']:.2f})")
    elif last["route"] == "simple":
        st.info(f"🚀 {last['label']} (model: {last['model']})")
    else:
        st.warning(f"🧠 {last['label']} (model: {last['model']})")

    column_one, column_two = st.columns(2)
    column_one.metric("Latency", f"{last['latency']:.2f} s")
    column_two.metric("Money saved", f"${last['saved']:.6f}")

    st.subheader("Response")
    st.write(last["response"])

if len(st.session_state.history) > 0:
    st.subheader("Recent requests")
    st.table(st.session_state.history[::-1][:10])

with st.sidebar:
    st.header("Stats")
    st.metric("Total money saved", f"${st.session_state.total_saved:.6f}")
    st.metric("Total requests", len(st.session_state.history))
    st.metric("Cache hits", st.session_state.cache_hits)
    st.metric("Items in cache", cache.size())
    if st.button("Clear cache"):
        cache.clear()
        st.rerun()
