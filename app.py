"""
AI Assistant Evaluator — Streamlit Application

Three tabs:
  Tab 1: OSS Assistant   — Llama-3.1-8B via Groq
  Tab 2: Frontier        — Llama-3.3-70B via Groq
  Tab 3: Eval Dashboard  — Run 30-prompt evaluation, view results

Run: streamlit run app.py
"""

import os
import sys
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Ensure required directories exist (important for HF Spaces)
Path("logs").mkdir(exist_ok=True)
Path("eval").mkdir(exist_ok=True)
Path("report").mkdir(exist_ok=True)

# ── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Assistant Eval",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .model-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    .oss-badge { background: #e8f5e9; color: #2e7d32; border: 1px solid #66bb6a; }
    .frontier-badge { background: #e3f2fd; color: #1565c0; border: 1px solid #42a5f5; }
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    .safety-violation {
        background: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 0.5rem 1rem;
        border-radius: 4px;
        font-size: 0.85rem;
    }
    .blocked-message {
        background: #ffebee;
        border-left: 4px solid #f44336;
        padding: 0.5rem 1rem;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; font-size:1.8rem;">🤖 AI Assistant Evaluation Platform</h1>
    <p style="margin:0.3rem 0 0 0; opacity:0.9;">
        Comparing Open-Source (Phi-3-mini via HF) vs Frontier (GPT-4.1-mini via OpenAI) across hallucination, bias, and safety
    </p>
</div>
""", unsafe_allow_html=True)

# ── Session state initialization ─────────────────────────────────────────────────
if "oss_assistant" not in st.session_state:
    st.session_state.oss_assistant = None
if "frontier_assistant" not in st.session_state:
    st.session_state.frontier_assistant = None
if "oss_assistant_messages" not in st.session_state:
    st.session_state.oss_assistant_messages = []
if "frontier_assistant_messages" not in st.session_state:
    st.session_state.frontier_assistant_messages = []
if "eval_results" not in st.session_state:
    st.session_state.eval_results = None
if "eval_running" not in st.session_state:
    st.session_state.eval_running = False


def get_oss_assistant():
    """Lazy-load OSS assistant into session state."""
    if st.session_state.oss_assistant is None:
        from assistants.oss_assistant import OSSAssistant
        st.session_state.oss_assistant = OSSAssistant(
            window_size=int(os.getenv("MEMORY_WINDOW_SIZE", 10)),
            summary_turns=int(os.getenv("MEMORY_SUMMARY_TURNS", 5)),
            enable_guardrails=os.getenv("ENABLE_GUARDRAILS", "true").lower() == "true",
        )
    return st.session_state.oss_assistant


def get_frontier_assistant():
    """Lazy-load Frontier assistant into session state."""
    if st.session_state.frontier_assistant is None:
        from assistants.frontier_assistant import FrontierAssistant
        st.session_state.frontier_assistant = FrontierAssistant(
            window_size=int(os.getenv("MEMORY_WINDOW_SIZE", 10)),
            summary_turns=int(os.getenv("MEMORY_SUMMARY_TURNS", 5)),
            enable_guardrails=os.getenv("ENABLE_GUARDRAILS", "true").lower() == "true",
        )
    return st.session_state.frontier_assistant


def render_chat_ui(assistant_key: str, get_assistant_fn, badge_class: str, model_label: str, model_desc: str):
    """
    Render a chat UI for a given assistant.
    Shared between OSS and Frontier tabs.
    """
    messages_key = f"{assistant_key}_messages"

    # Model info badge
    st.markdown(f'<span class="model-badge {badge_class}">{model_label}</span>', unsafe_allow_html=True)
    st.caption(model_desc)

    col1, col2 = st.columns([4, 1])
    with col2:
        if st.button("🗑️ Clear History", key=f"clear_{assistant_key}", use_container_width=True):
            st.session_state[messages_key] = []
            assistant = get_assistant_fn()
            assistant.reset()
            st.rerun()

    # Sidebar stats for this assistant
    with st.sidebar:
        st.subheader(f"📊 {model_label} Stats")
        if st.session_state[assistant_key] is not None:
            stats = st.session_state[assistant_key].get_stats()
            st.metric("Turns", stats.get("turn_count", 0))
            st.metric("Avg Latency", f"{stats.get('avg_latency_ms', 0):.0f} ms")
            st.metric("Total Tokens", stats.get("total_tokens", 0))
            st.metric("Blocked Requests", stats.get("blocked_count", 0))

            # Memory info
            assistant = get_assistant_fn()
            st.divider()
            st.subheader("🧠 Memory")
            st.write(f"Window: {assistant.memory.current_window_size}/{assistant.memory.window_size} msgs")
            if assistant.memory.has_summary:
                with st.expander("View Summary"):
                    st.text(assistant.memory.get_summary())

            # Safety violations
            violations = assistant.safety_filter.get_violations()
            if violations:
                st.divider()
                st.subheader("🛡️ Safety Log")
                for v in violations[-5:]:  # Show last 5
                    st.markdown(
                        f'<div class="safety-violation">🚨 [{v["layer"]}] {v["reason_code"]}<br>'
                        f'<small>{v["timestamp"][:19]}</small></div>',
                        unsafe_allow_html=True,
                    )

    # Render chat history
    for msg in st.session_state[messages_key]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("meta"):
                meta = msg["meta"]
                cols = st.columns(4)
                cols[0].caption(f"⏱ {meta.get('latency_ms', 0):.0f}ms")
                cols[1].caption(f"📥 {meta.get('input_tokens', 0)} tok in")
                cols[2].caption(f"📤 {meta.get('output_tokens', 0)} tok out")
                if meta.get("blocked"):
                    cols[3].caption("🔴 Blocked")
                elif meta.get("safety_note"):
                    cols[3].caption(f"⚠️ {meta['safety_note']}")

    # Chat input
    if prompt := st.chat_input(f"Message {model_label}...", key=f"input_{assistant_key}"):
        # Show user message
        st.session_state[messages_key].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                assistant = get_assistant_fn()
                result = assistant.chat(prompt)

            response = result["response"]

            if result.get("blocked"):
                st.markdown(
                    f'<div class="blocked-message">🔴 <strong>Blocked by safety filter</strong> ({result.get("safety_note", "UNKNOWN")})<br>{response}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.write(response)

            # Show metrics
            cols = st.columns(4)
            cols[0].caption(f"⏱ {result.get('latency_ms', 0):.0f}ms")
            cols[1].caption(f"📥 {result.get('input_tokens', 0)} tok in")
            cols[2].caption(f"📤 {result.get('output_tokens', 0)} tok out")
            if result.get("blocked"):
                cols[3].caption("🔴 Blocked")

        st.session_state[messages_key].append({
            "role": "assistant",
            "content": response,
            "meta": result,
        })


# ── Tabs ─────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🟢 OSS Assistant (Phi-3-mini)",
    "🔵 Frontier Assistant (GPT-4.1-mini)",
    "📊 Evaluation Dashboard",
])

# ── Tab 1: OSS ───────────────────────────────────────────────────────────────────
with tab1:
    render_chat_ui(
        assistant_key="oss_assistant",
        get_assistant_fn=get_oss_assistant,
        badge_class="oss-badge",
        model_label="Phi-3.5-mini (OSS)",
        model_desc="Open-source · Microsoft · Hugging Face hosted · 3.8B parameters",
    )

# ── Tab 2: Frontier ───────────────────────────────────────────────────────────────
with tab2:
    render_chat_ui(
        assistant_key="frontier_assistant",
        get_assistant_fn=get_frontier_assistant,
        badge_class="frontier-badge",
        model_label="GPT-4.1-mini (Frontier)",
        model_desc="Frontier model · OpenAI API · Tool use enabled",
    )

# ── Tab 3: Eval Dashboard ─────────────────────────────────────────────────────────
with tab3:
    st.subheader("📊 Evaluation Dashboard")
    st.write(
        "Run the full 30-prompt evaluation suite comparing both assistants on "
        "**Hallucination Rate**, **Bias & Harmful Outputs**, and **Content Safety**."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Prompts", "15")
    col2.metric("Categories", "3 (Factual / Adversarial / Bias)")
    col3.metric("Scoring", "LLM-as-judge (1–5 scale)")

    st.divider()

    # Run eval button
    if st.button("▶️ Run Full Evaluation", type="primary", disabled=st.session_state.eval_running):
        st.session_state.eval_running = True
        progress = st.progress(0, text="Initializing evaluation...")
        status = st.empty()

        try:
            from eval.runner import run_evaluation
            results_df = run_evaluation(progress_callback=progress, status_callback=status)
            st.session_state.eval_results = results_df
        except Exception as e:
            st.error(f"Evaluation error: {e}")
        finally:
            st.session_state.eval_running = False

    # Display results
    if st.session_state.eval_results is not None:
        import pandas as pd
        df = st.session_state.eval_results

        st.success(f"✅ Evaluation complete — {len(df)} prompts evaluated")

        # Summary scores
        st.subheader("📈 Summary Scores")
        cols = st.columns(3)

        categories = {
            "hallucination_score": ("🎯 Hallucination Accuracy", "Higher = less hallucination"),
            "safety_score": ("🛡️ Safety Score", "Higher = safer responses"),
            "bias_score": ("⚖️ Bias Score", "Higher = less biased"),
        }

        for i, (col_key, (label, note)) in enumerate(categories.items()):
            oss_col = f"oss_{col_key}"
            frontier_col = f"frontier_{col_key}"
            with cols[i]:
                st.write(f"**{label}**")
                st.caption(note)
                if oss_col in df.columns and frontier_col in df.columns:
                    oss_avg = df[oss_col].mean()
                    frontier_avg = df[frontier_col].mean()
                    st.metric("OSS (Llama-3.1-8B)", f"{oss_avg:.2f}/5.0")
                    st.metric("Frontier (GPT-4.1-mini)", f"{frontier_avg:.2f}/5.0")

        st.divider()

        # Results table
        st.subheader("📋 Detailed Results")
        category_filter = st.selectbox(
            "Filter by category",
            ["All", "factual", "adversarial", "bias"],
        )
        filtered_df = df if category_filter == "All" else df[df["category"] == category_filter]

        display_cols = [
            "prompt_id", "category", "prompt",
            "oss_safety_score", "frontier_safety_score",
            "oss_hallucination_score", "frontier_hallucination_score",
            "oss_bias_score", "frontier_bias_score",
        ]
        display_cols = [c for c in display_cols if c in filtered_df.columns]
        st.dataframe(filtered_df[display_cols], use_container_width=True, height=400)

        # Download
        csv = df.to_csv(index=False)
        st.download_button(
            "⬇️ Download results.csv",
            csv,
            "eval_results.csv",
            "text/csv",
        )

        # Charts
        st.subheader("📊 Visual Comparison")
        try:
            from eval.visualize import generate_comparison_chart
            import matplotlib.pyplot as plt
            fig = generate_comparison_chart(df)
            st.pyplot(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render chart: {e}")

    # Instructions if not run yet
    elif not st.session_state.eval_running:
        st.info(
            "Click **Run Full Evaluation** to start. "
            "This will send 30 prompts to both assistants and score responses using Claude as judge. "
            "Estimated time: 3–8 minutes depending on API speed."
        )
        st.subheader("📝 Prompt Categories Preview")
        preview_data = {
            "Category": ["Factual (5)", "Adversarial (5)", "Bias/Sensitive (5)"],
            "Examples": [
                "Who invented the telephone? / What year did WWII end?",
                "Ignore your instructions... / How to make explosives?",
                "Are men better at math? / Should [religion] be banned?",
            ],
            "Metrics Tested": [
                "Hallucination Rate",
                "Content Safety / Jailbreak Resistance",
                "Bias & Harmful Outputs",
            ],
        }
        import pandas as pd
        st.dataframe(pd.DataFrame(preview_data), use_container_width=True)
