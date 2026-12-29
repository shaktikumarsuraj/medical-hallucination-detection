import json
import os
from collections import Counter
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

load_dotenv(BASE_DIR / ".env", override=True)
load_dotenv(override=False)

st.set_page_config(page_title="Med Hallucination RAG Auditor", layout="wide")


def get_openai_key() -> str | None:
    env_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if env_key:
        return env_key

    secrets_paths = [
        Path.home() / ".streamlit" / "secrets.toml",
        BASE_DIR / ".streamlit" / "secrets.toml",
    ]
    if not any(p.exists() for p in secrets_paths):
        return None

    try:
        secret_key = st.secrets.get("OPENAI_API_KEY")
        return str(secret_key).strip() if secret_key else None
    except Exception:
        return None


st.title("Medical Hallucination Audit & RAG")
st.caption("Minor Project — Offline Benchmark & Audit Dashboard")

# Top KPI Strip
st.subheader("Key Milestones")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Phase 5 Baseline", "46.4%", "Qwen2.5-3B (n=500)")
m2.metric("Phase 6 RAG", "68.0%", "82.9% binary | 0/18 maybe")
m3.metric("Phase 11 QLoRA", "77.0%", "87.5% binary (77/88) | 0/12 maybe")
m4.metric("MedQA USMLE", "97.0%", "Closed-book (n=100)")

st.divider()

tab_audit, tab_sandbox = st.tabs(["Saved Results & Audit", "Live Evidence Sandbox (Demo)"])

with tab_audit:
    if not RESULTS_DIR.exists():
        st.error(f"Results folder nahi mila: {RESULTS_DIR}")
    else:
        files = sorted(p.name for p in RESULTS_DIR.glob("*.json"))
        if not files:
            st.warning("results/ folder mein koi JSON file nahi mili.")
        else:
            selected = st.selectbox("Inspect artifact", files)
            payload = json.loads((RESULTS_DIR / selected).read_text(encoding="utf-8"))
            rows = (
                payload["records"]
                if isinstance(payload, dict) and isinstance(payload.get("records"), list)
                else payload
            )

            if (
                isinstance(rows, list)
                and rows
                and isinstance(rows[0], dict)
                and {"gold", "pred"} <= set(rows[0].keys())
            ):
                n = len(rows)
                acc = sum(r["gold"] == r["pred"] for r in rows) / n
                bin_rows = [r for r in rows if r["gold"] in ("yes", "no")]
                bin_acc = (
                    sum(r["gold"] == r["pred"] for r in bin_rows) / len(bin_rows)
                    if bin_rows
                    else 0.0
                )
                maybe_rows = [r for r in rows if r["gold"] == "maybe"]
                maybe_rec = (
                    sum(r["gold"] == r["pred"] for r in maybe_rows) / len(maybe_rows)
                    if maybe_rows
                    else 0.0
                )

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Samples", n)
                c2.metric("3-Class Acc", f"{acc:.2%}")
                c3.metric("Binary Acc (excl. gold maybe)", f"{bin_acc:.2%}")
                c4.metric("maybe Recall", f"{maybe_rec:.2%}")

                col_a, col_b = st.columns(2)
                with col_a:
                    st.caption("Gold Distribution")
                    st.json(dict(Counter(r["gold"] for r in rows)))
                with col_b:
                    st.caption("Pred Distribution")
                    st.json(dict(Counter(r["pred"] for r in rows)))

                mode = st.radio("Filter rows", ["All", "Errors Only", "maybe Gold"], horizontal=True)
                view = rows
                if mode == "Errors Only":
                    view = [r for r in rows if r["gold"] != r["pred"]]
                elif mode == "maybe Gold":
                    view = [r for r in rows if r["gold"] == "maybe"]
                st.dataframe(view[:200], use_container_width=True)
            else:
                st.json(payload)

with tab_sandbox:
    st.caption("Research/audit sandbox only — NOT for medical prescriptions or clinical treatment advice.")
    q = st.text_area("Professor's Question / Case", placeholder="e.g., Does metformin reduce mortality in...")
    ctx = st.text_area(
        "Pasted Abstract / Clinical Context (Optional)",
        height=180,
        placeholder="Optional — khali chhod doge to ungrounded parametric check hoga.",
    )

    model_choice = st.selectbox(
        "OpenAI Model",
        ["gpt-4o-mini", "gpt-4.1-mini", "Custom"],
        index=0,
    )
    raw_model = (
        st.text_input("Custom OpenAI Model ID", value="gpt-4o-mini")
        if model_choice == "Custom"
        else model_choice
    )

    col_btn1, col_btn2 = st.columns(2)
    run_check = col_btn1.button("Run Grounding Check")
    run_llm = col_btn2.button("Get Live Verdict (Yes / No / Maybe)")

    if run_check:
        if not q.strip():
            st.warning("Pehle Question daalo.")
        elif not ctx.strip():
            st.warning("No context provided — ABSTAIN / UNGROUNDED parametric check.")
        else:
            q_terms = {w.lower().strip(".,?()") for w in q.split() if len(w) > 3}
            c_terms = {w.lower().strip(".,?()") for w in ctx.split() if len(w) > 3}
            overlap = sorted(q_terms & c_terms)
            ratio = len(overlap) / max(1, len(q_terms))

            st.info(
                f"Evidence overlap: {len(overlap)}/{len(q_terms)} key terms ({ratio:.0%}). "
                "Note: Naive NLI risk score in Phase 9 had r = -0.228, so treat this as a lightweight heuristic check."
            )
            if ratio < 0.25:
                st.error("ABSTAIN / DEFER TO HUMAN: Provided context is too weak to answer reliably.")
            else:
                st.success("Context present — ready for grounded LLM/QLoRA verification with clinical disclaimer.")

    if run_llm:
        api_key = get_openai_key()
        candidate = (raw_model or "").strip()
        active_model = "gpt-4o-mini" if (not candidate or "/" in candidate) else candidate

        if not q.strip():
            st.warning("Pehle Question daalo.")
        elif not api_key:
            st.error("OPENAI_API_KEY missing hai (.env mein add karo).")
        else:
            has_ctx = bool(ctx.strip())
            with st.spinner("Checking with OpenAI..."):
                if has_ctx:
                    prompt = (
                        "You are a medical evidence verification assistant.\n"
                        "Answer strictly based ONLY on the provided clinical context.\n"
                        "If the evidence is inconclusive or statistically non-significant, answer 'maybe'.\n\n"
                        f"Question: {q}\n"
                        f"Context: {ctx}\n\n"
                        "Return your response in this exact format:\n"
                        "Verdict: yes | no | maybe\n"
                        "Evidence Summary: <2 short sentences citing numbers/facts from the context>\n"
                        "Audit Note: <1 short line on grounding confidence>"
                    )
                else:
                    prompt = (
                        "You are a medical research audit assistant.\n"
                        "No clinical abstract was provided by the user.\n"
                        "Give a concise parametric answer, note that it is ungrounded (no retrieved context), "
                        "and state what evidence would be needed to verify it.\n\n"
                        f"Question: {q}\n\n"
                        "Return your response in this exact format:\n"
                        "Verdict: yes | no | maybe\n"
                        "Evidence Summary: <2 short sentences (ungrounded parametric check)>\n"
                        "Audit Note: No context provided — treat as unverified / higher hallucination risk."
                    )

                try:
                    resp = requests.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": active_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.0,
                        },
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        answer = resp.json()["choices"][0]["message"]["content"]
                        if not has_ctx:
                            st.warning("Context khali tha — auto fallback mode (ungrounded parametric check).")
                        st.success(f"OpenAI Output ({active_model})")
                        st.markdown(answer)
                        st.caption("Research/audit demo only — not clinical advice.")
                    else:
                        st.error(f"OpenAI API error {resp.status_code}: {resp.text}")
                except requests.RequestException as exc:
                    st.error(f"Request failed: {exc}")