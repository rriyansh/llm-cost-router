import pandas as pd
import streamlit as st

from src.config import DEFAULT_THRESHOLD, GUIDE_FILE, MAX_PROMPT_CHARS
from src.security import strip_images
from src.service import RouterService, get_setup_status

st.set_page_config(page_title="LLM Cost Router", page_icon="💸")

SESSION_HISTORY_LIMIT = 10

ROUTE_MODES = {
    "Auto (recommended)": None,
    "Always Fast model": "simple",
    "Always Heavy model": "complex",
}

EXAMPLES = [
    ("1. Simple question", "What is the capital of France?"),
    ("2. Same meaning, new words", "Which city is the capital of France?"),
    (
        "3. Complex task",
        "Explain step by step how to design a scalable microservices architecture",
    ),
    (
        "4. Compare topics",
        "Compare SQL and NoSQL databases and analyze the trade-offs for an online shop",
    ),
]


@st.cache_resource(show_spinner=False)
def load_service():
    return RouterService()


def read_guide():
    try:
        with open(GUIDE_FILE, "r", encoding="utf-8") as file:
            return file.read()
    except OSError:
        return "The guide file (guide.md) was not found in the project folder."


def init_state():
    defaults = {
        "prompt_box": "",
        "history": [],
        "session_request_count": 0,
        "last_result": None,
        "confirm_clear_cache": False,
        "confirm_reset_stats": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def use_example(text):
    st.session_state.prompt_box = text


def clear_cache_action():
    service.cache.clear()
    st.session_state.confirm_clear_cache = False


def clear_session_history():
    st.session_state.history = []
    st.session_state.session_request_count = 0


def reset_stats_action():
    service.stats.reset()
    clear_session_history()
    st.session_state.last_result = None
    st.session_state.confirm_reset_stats = False


def show_result(result):
    route = result["route"]
    if route == "cache":
        st.success(f"⚡ {result['label']} (similarity: {result['similarity']:.2f})")
    elif route == "simple":
        st.info(f"🚀 {result['label']} (model: {result['model']})")
    else:
        st.warning(f"🧠 {result['label']} (model: {result['model']})")

    if len(result["sensitive"]) > 0:
        found = ", ".join(result["sensitive"])
        st.warning(f"Your prompt looks like it contains: {found}. Prompts like this are never saved in the cache.")

    first, second, third = st.columns(3)
    first.metric("Latency", f"{result['latency']:.2f} s")
    second.metric("Estimated savings", f"${result['saved']:.6f}")
    third.metric("Estimated request cost", f"${result['spent']:.6f}")

    st.subheader("Response")
    st.markdown(strip_images(result["text"]))
    source = result["usage_source"]
    st.caption(
        f"Tokens: {result['input_tokens']} in, {result['output_tokens']} out "
        f"({source if source != 'none' else 'no provider call'}). "
        f"Provider attempts: {result['provider_attempts']}."
    )
    if result["truncated"]:
        st.warning("The provider hit the output budget. The partial answer was not cached.")

    with st.expander("Why this route?"):
        for reason in result["reasons"]:
            st.write("• " + reason)
        if route == "cache":
            st.write("Matched an earlier prompt:")
            st.text(result["matched_prompt"])


init_state()
service = load_service()
status = get_setup_status()

st.title("💸 LLM Cost Router")
st.caption("Checks the cache first, then picks a cheap or a powerful model for you.")

if not status["simple"]["key_ready"] or not status["complex"]["key_ready"]:
    st.warning("An API key is missing. Add your keys to the .env file, restart the app, and open the Guide tab for the steps.")

with st.sidebar:
    st.header("⚙️ Settings")
    mode_name = st.radio("Routing mode", list(ROUTE_MODES.keys()))
    use_cache = st.checkbox("Reuse cached answers", value=True)
    semantic_cache = st.checkbox("Also match similar wording", value=False, disabled=not use_cache)
    threshold = st.slider(
        "Cache similarity threshold",
        min_value=0.90,
        max_value=1.0,
        value=DEFAULT_THRESHOLD,
        step=0.01,
        disabled=not semantic_cache,
        help="Higher means stricter matching. Lower means more cache hits but a higher risk of a wrong cached answer.",
    )

    st.divider()
    st.header("🔌 Setup status")
    for route_key, title in (("simple", "Fast model"), ("complex", "Heavy model")):
        item = status[route_key]
        if not item["key_ready"]:
            st.error(f"{title}: API key missing")
        elif not item["url_ok"]:
            st.error(f"{title}: base URL must use https")
        else:
            st.success(f"{title}: {item['model']}")

    st.divider()
    st.header("🧹 Cache")
    st.checkbox("I understand this deletes all saved answers", key="confirm_clear_cache")
    st.button(
        "Clear cache",
        disabled=not st.session_state.confirm_clear_cache,
        on_click=clear_cache_action,
    )

chat_tab, dashboard_tab, guide_tab = st.tabs(["💬 Chat", "📊 Dashboard", "📖 Guide"])

with chat_tab:
    st.subheader("Ask something")
    st.caption("Click an example to fill the box, or type your own prompt. Try the examples in order.")

    columns = st.columns(2)
    for index, (label, text) in enumerate(EXAMPLES):
        columns[index % 2].button(
            label,
            key=f"example_{index}",
            on_click=use_example,
            args=(text,),
        )

    st.text_area(
        "Enter your prompt",
        key="prompt_box",
        height=140,
        max_chars=MAX_PROMPT_CHARS,
        placeholder="Type your question here...",
    )
    send_clicked = st.button("Send", type="primary")

    if send_clicked:
        decision = st.empty()
        with st.spinner("Working on it..."):
            for event, payload in service.stream(
                st.session_state.prompt_box,
                force_route=ROUTE_MODES[mode_name],
                threshold=threshold if semantic_cache else None,
                use_cache=use_cache,
            ):
                if event == "decision":
                    choice = {"cache": "Local cache", "simple": "Fast model", "complex": "Heavy model"}
                    decision.caption(f"Selected route: {choice[payload['route']]}")
                else:
                    result = payload
        decision.empty()
        if result["error"] != "":
            st.session_state.last_result = None
            st.error(result["error"])
        else:
            st.session_state.last_result = result
            st.session_state.session_request_count += 1
            st.session_state.history.append(
                {
                    "Request": st.session_state.session_request_count,
                    "Route": result["label"],
                    "Latency (s)": f"{result['latency']:.2f}",
                    "Spent ($)": f"{result['spent']:.6f}",
                    "Saved ($)": f"{result['saved']:.6f}",
                }
            )
            del st.session_state.history[:-SESSION_HISTORY_LIMIT]

    if st.session_state.last_result is not None:
        show_result(st.session_state.last_result)

with dashboard_tab:
    summary = service.stats.summary()

    st.subheader("Your savings")
    first, second, third = st.columns(3)
    first.metric("Estimated savings vs heavy", f"${summary['total_saved']:.6f}")
    second.metric("Estimated spend", f"${summary['total_spent']:.6f}")
    third.metric("Cache hit rate", f"{summary['hit_rate']:.0f}%")

    fourth, fifth, sixth = st.columns(3)
    fourth.metric("Total requests", int(summary["total_requests"]))
    fifth.metric("Average latency", f"{summary['average_latency']:.2f} s")
    sixth.metric("Items in cache", service.cache.size())
    st.caption(
        f"Provider attempts: {summary['provider_attempts']:,}. Reported tokens: "
        f"{summary['provider_reported_input_tokens']:,} in, "
        f"{summary['provider_reported_output_tokens']:,} out. "
        f"Includes {summary['failed_reported_usage_calls']:,} failed completions with reported usage. "
        "Pricing estimates are not provider invoices."
    )

    chart_data = pd.DataFrame(
        {
            "Requests": [
                int(summary["cache_hits"]),
                int(summary["fast_requests"]),
                int(summary["heavy_requests"]),
            ]
        },
        index=["Cache hit", "Fast model", "Heavy model"],
    )
    st.bar_chart(chart_data)

    st.subheader("Recent requests in this session")
    st.caption(f"Last {SESSION_HISTORY_LIMIT} successful requests. Prompt text is not included.")
    if len(st.session_state.history) == 0:
        st.write("No requests yet in this session.")
    else:
        st.table(st.session_state.history[::-1])
        st.button(
            "Clear recent requests",
            on_click=clear_session_history,
            help="Clears only this session’s recent requests, not cache or saved statistics.",
        )

    with st.expander("What is saved in the cache?"):
        cached_items = service.cache.list_items(20)
        if len(cached_items) == 0:
            st.write("The cache is empty.")
        else:
            st.dataframe(cached_items)

    with st.expander("Reset statistics"):
        st.checkbox("I understand this resets all saved statistics", key="confirm_reset_stats")
        st.button(
            "Reset statistics",
            disabled=not st.session_state.confirm_reset_stats,
            on_click=reset_stats_action,
        )

with guide_tab:
    st.markdown(read_guide())
