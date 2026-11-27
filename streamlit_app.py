"""Nikhat Legal Triage Assistant.

Run locally with:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

The default model is an open-weight Hugging Face instruct model. The model is
loaded only when the user submits a request, which keeps the app startup fast.
"""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Iterator
from datetime import datetime
import logging
import os
from pathlib import Path
from threading import Lock, Thread
from typing import Any

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_QUESTION_CHARACTERS = 3000
MAX_NEW_TOKENS = 128
MAX_GENERATION_SECONDS = 90
LOGO_PATH = Path(__file__).parent / "assets" / "nikhat-shaikh-logo.png"
logger = logging.getLogger(__name__)
MODEL_GENERATION_LOCK = Lock()


st.set_page_config(
    page_title="Nikhat Shaikh · Legal Information",
    page_icon="⚖️",
    layout="wide",
)


def inject_theme() -> None:
    """Match the main Nikhat website's paper, ink and gold visual language."""
    st.markdown(
        """
        <style>
        :root {
          --paper: #fbf9f5;
          --wash: #f5f2ec;
          --ink: #1c2531;
          --ink-soft: #4e5660;
          --muted: #77756e;
          --line: #e6dfd3;
          --gold: #b89a5d;
          --gold-dark: #80633b;
          --serif: 'Iowan Old Style', 'Baskerville Old Face', 'Palatino Linotype', Georgia, serif;
          --sans: 'Aptos', 'Segoe UI', Arial, sans-serif;
        }

        html, body, [class*="css"] { font-family: var(--sans); }
        .stApp { background: var(--paper); color: var(--ink); }
        [data-testid="stAppViewContainer"] { background: var(--paper); }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { visibility: hidden; }
        #MainMenu, footer { visibility: hidden; }
        .block-container { max-width: 1180px !important; padding: 1.75rem 3.5rem 4rem !important; }

        h1, h2, h3 { font-family: var(--serif) !important; color: var(--ink) !important; font-weight: 400 !important; letter-spacing: -0.04em; }
        h1 { font-size: clamp(2.8rem, 5vw, 4.8rem) !important; line-height: 1 !important; margin-bottom: .65rem !important; }
        h2 { font-size: 2rem !important; }
        p, label, .stMarkdown { color: var(--ink-soft); }
        .stCaption, small { color: var(--muted) !important; }

        .nikhat-header { display:flex; align-items:center; justify-content:space-between; min-height:88px; border-bottom:1px solid var(--line); margin-bottom:3.6rem; }
        .nikhat-brand { display:flex; align-items:center; gap:14px; color:var(--ink); }
        .nikhat-logo { width:68px; height:68px; display:block; object-fit:contain; flex:0 0 68px; }
        .nikhat-wordmark { font-family:var(--serif); font-size:22px; letter-spacing:.04em; }
        .nikhat-submark { display:block; color:var(--muted); font-family:var(--sans); font-size:10px; letter-spacing:.16em; margin-top:3px; }
        .nikhat-nav { color:var(--muted); font-size:12px; letter-spacing:.13em; text-transform:uppercase; }
        .gold-rule { width:34px; height:1px; background:var(--gold); display:inline-block; vertical-align:middle; margin-right:10px; }
        .eyebrow { color:var(--gold-dark) !important; font-size:12px; font-weight:600; letter-spacing:.14em; text-transform:uppercase; }
        .hero-copy { max-width:720px; }
        .hero-copy em { color:var(--gold-dark); font-style:normal; }
        .hero-intro { color:var(--ink); font-family:var(--serif); font-size:1.3rem; }
        .hero-intro span { color:var(--muted); font-family:var(--sans); font-size:.9rem; letter-spacing:.03em; }
        .info-strip { margin:2.3rem 0 2rem; padding:1.25rem 1.5rem; border-top:2px solid var(--gold); background:var(--ink); color:#fffdfa; }
        .info-strip p { margin:0; color:rgb(255 253 250 / 72%); font-size:.9rem; }
        .info-strip strong { color:#d7bd93; font-family:var(--serif); font-size:1.1rem; font-weight:400; }
        .privacy-card { margin:1.45rem 0 1.25rem; padding:1rem 1rem 1.05rem; background:#fffdfa; border:1px solid var(--line); border-left:3px solid var(--gold); }
        .privacy-card .privacy-title { margin:0 0 .45rem; color:var(--ink); font-family:var(--serif); font-size:1.05rem; }
        .privacy-card p { margin:0; color:var(--ink-soft); font-size:.78rem; line-height:1.55; }
        .privacy-card span { display:block; margin-top:.45rem; color:var(--muted); font-size:.72rem; }

        [data-testid="stSidebar"] { background:var(--wash); border-right:1px solid var(--line); }
        [data-testid="stSidebar"] .block-container { padding:2rem 1.5rem; }
        [data-testid="stSidebar"] h2 { font-size:1.55rem !important; margin-bottom:.4rem !important; }
        [data-testid="stTextArea"] { margin-top:.25rem; }
        [data-testid="stTextArea"] textarea, .stSelectbox div[data-baseweb="select"] > div { border:1px solid #dcd5c9; border-radius:2px; background:#fffdfa; color:var(--ink); }
        [data-testid="stTextArea"] textarea { min-height:180px !important; height:180px !important; padding:1rem 1.1rem !important; line-height:1.65 !important; font-size:1rem !important; }
        [data-testid="stTextArea"] textarea:focus { border-color:var(--gold-dark); box-shadow:0 0 0 1px var(--gold-dark); }
        [data-testid="stButton"] button, [data-testid="stDownloadButton"] button { border-radius:2px; border:1px solid var(--ink); background:var(--ink); color:#fff; min-height:46px; font-weight:600; letter-spacing:.01em; }
        [data-testid="stButton"] button p, [data-testid="stDownloadButton"] button p { margin:0; color:inherit; }
        [data-testid="stButton"] button[kind="primary"] { background:var(--ink) !important; border-color:var(--ink) !important; color:#fffdfa !important; }
        [data-testid="stButton"] button[kind="secondary"] { background:transparent !important; border-color:var(--line) !important; color:var(--ink) !important; }
        [data-testid="stDownloadButton"] button { background:var(--gold-dark) !important; border-color:var(--gold-dark) !important; color:#fffdfa !important; }
        [data-testid="stButton"] button[kind="primary"]:hover, [data-testid="stDownloadButton"] button:hover { background:#604a2e !important; border-color:#604a2e !important; color:#fffdfa !important; }
        [data-testid="stButton"] button[kind="secondary"]:hover { background:var(--wash) !important; border-color:var(--gold-dark) !important; color:var(--ink) !important; }
        [data-testid="stHorizontalBlock"] { gap:1rem; margin-top:.35rem; }
        [data-testid="stAlert"] { border-radius:2px; border-left-color:var(--gold); background:#f7f1e7; }
        [data-testid="stMarkdownHeading"] a { display:none; }
        .error-card, .validation-card { margin:1.25rem 0; padding:1rem 1.2rem; border:1px solid var(--line); border-left:3px solid var(--gold-dark); background:#fffdfa; }
        .error-card .error-title, .validation-card .validation-title { margin:0 0 .35rem; color:var(--ink); font-family:var(--serif); font-size:1.15rem; }
        .error-card p, .validation-card p { margin:0; color:var(--ink-soft); font-size:.88rem; line-height:1.55; }
        .error-card .technical-detail { display:inline-block; margin-top:.55rem; padding:.2rem .45rem; background:var(--wash); color:var(--muted); font-family:ui-monospace, SFMono-Regular, Consolas, monospace; font-size:.72rem; }
        .answer-card { padding:1.8rem 2rem; border:1px solid var(--line); border-top:2px solid var(--gold); background:#fffdfa; box-shadow:0 16px 42px rgb(34 29 22 / 5%); }
        .answer-card h3 { font-size:1.7rem !important; margin-top:0 !important; }
        .disclaimer { margin-top:3rem; padding-top:1rem; border-top:1px solid var(--line); color:var(--muted); font-size:.78rem; line-height:1.7; }
        @media (max-width: 700px) { .block-container { padding:1rem 1.2rem 3rem !important; } .nikhat-header { margin-bottom:2.5rem; } .nikhat-nav { display:none; } .answer-card { padding:1.2rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def logo_data_uri() -> str:
    """Return the shared website logo as an inline image for the header."""
    encoded_logo = b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded_logo}"


def legal_prompt(
    question: str,
    jurisdiction: str,
    category: str,
    language: str,
) -> str:
    """Create a cautious, structured prompt for the local model."""
    return f"""You are Nikhat, a legal information assistant.

Give general legal information, not legal advice. Never claim to be a lawyer,
never invent statutes, case citations, deadlines, or legal rights, and say when
you are uncertain. Ask for missing facts before making specific observations.
Encourage the user to contact a qualified local lawyer for urgent or important
matters. If there is immediate danger, advise contacting local emergency
services or a trusted authority.

Keep the response concise (around 100 words). Use these sections:
1. Summary
2. Areas to check and practical next steps
3. Documents to gather and questions for a lawyer
4. Uncertainties and safety note

Jurisdiction: {jurisdiction}
Issue category: {category}
Preferred language: {language}
User's description:
{question}
"""


def get_hf_token() -> str | None:
    """Return an optional Hub token for downloading the public model."""
    hf_token = (os.getenv("HF_TOKEN") or "").strip()
    if not hf_token:
        try:
            hf_token = (st.secrets.get("HF_TOKEN") or "").strip()
        except StreamlitSecretNotFoundError:
            return None

    return hf_token or None


@st.cache_resource(show_spinner=False)
def load_model() -> Any:
    """Load the small open-weight model once per Streamlit process."""
    from transformers import pipeline

    model_options = {
        "device_map": "auto",
        "dtype": "auto",
    }
    hf_token = get_hf_token()
    if hf_token:
        model_options["token"] = hf_token

    return pipeline("text-generation", model=MODEL_ID, **model_options)


def generate_answer(prompt: str, generator: Any) -> Iterator[str]:
    """Stream a bounded response from the local model."""
    from transformers import TextIteratorStreamer

    streamer = TextIteratorStreamer(
        generator.tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    generation_errors: list[Exception] = []

    def run_generation() -> None:
        try:
            with MODEL_GENERATION_LOCK:
                generator(
                    prompt,
                    max_new_tokens=MAX_NEW_TOKENS,
                    max_time=MAX_GENERATION_SECONDS,
                    do_sample=False,
                    streamer=streamer,
                )
        except Exception as exc:
            generation_errors.append(exc)
            streamer.end()

    generation_thread = Thread(target=run_generation, daemon=True)
    generation_thread.start()

    has_output = False
    for text in streamer:
        if text:
            has_output = True
            yield text

    generation_thread.join()
    if generation_errors:
        raise generation_errors[0]
    if not has_output:
        raise RuntimeError("The model returned an empty response.")


def main() -> None:
    inject_theme()
    logo_uri = logo_data_uri()
    st.markdown(
        f"""
        <header class="nikhat-header">
          <div class="nikhat-brand">
            <img class="nikhat-logo" src="{logo_uri}" alt="Nikhat Shaikh Advocate logo">
            <div><span class="nikhat-wordmark">NIKHAT SHAIKH</span><span class="nikhat-submark">ADVOCATE · HIGH COURT, MUMBAI</span></div>
          </div>
          <span class="nikhat-nav">Legal information assistant</span>
        </header>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-copy">
          <p class="eyebrow"><span class="gold-rule"></span> BEFORE A CONSULTATION</p>
          <h1>A more focused <em>first conversation.</em></h1>
          <p class="hero-intro">Understand your legal situation before speaking with a qualified lawyer.<br><span>General information for criminal, family, civil and documentation matters.</span></p>
        </div>
        <div class="info-strip"><strong>How this works</strong><p>Share a general description, choose your jurisdiction and receive a structured information brief with possible legal areas, practical next steps and questions to ask a lawyer.</p></div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown('<p class="eyebrow"><span class="gold-rule"></span> CASE DETAILS</p>', unsafe_allow_html=True)
        jurisdiction = st.selectbox(
            "Jurisdiction",
            ["India", "United States", "United Kingdom", "Other / unsure"],
        )
        category = st.selectbox(
            "Issue category",
            [
                "General legal question",
                "Family and personal law",
                "Property and tenancy",
                "Employment",
                "Consumer dispute",
                "Cybercrime or online abuse",
                "Criminal matter",
            ],
        )
        language = st.selectbox("Response language", ["English", "Hindi", "Urdu"])
        st.divider()
        st.markdown(
            """
            <aside class="privacy-card">
              <p class="privacy-title">Protect your privacy</p>
              <p>This app runs the model on its Streamlit host. Leave out names, addresses, passwords, account numbers and other identifying details.</p>
              <span>Your question is not sent to a hosted inference API. General information only · Not a substitute for a lawyer</span>
            </aside>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Small local model: `{MODEL_ID}`")

    if "answer" not in st.session_state:
        st.session_state.answer = ""
    if "question" not in st.session_state:
        st.session_state.question = ""

    question = st.text_area(
        "Describe what happened",
        value=st.session_state.question,
        height=180,
        max_chars=MAX_QUESTION_CHARACTERS,
        placeholder=(
            "Example: My landlord is refusing to return my security deposit. "
            "What facts and documents should I prepare?"
        ),
    )

    st.caption(
        "The first response downloads and loads the model on the app host and can take a few minutes. "
        "Later responses are faster. Answers stream as they are generated and are capped at "
        "90 seconds or 128 tokens. If downloads are rate-limited, an optional HF_TOKEN "
        "can authenticate model downloads; it is not used to send questions to an inference API."
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        submitted = st.button("Analyze my situation", type="primary", width="stretch")
    with col2:
        if st.button("Clear", width="stretch"):
            st.session_state.answer = ""
            st.session_state.question = ""
            st.rerun()

    answer_streamed_this_run = False
    if submitted:
        if len(question.strip()) < 20:
            st.markdown(
                """
                <div class="validation-card">
                  <p class="validation-title">A little more context would help</p>
                  <p>Please describe what happened in at least a few sentences so the assistant can prepare a useful information brief.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        st.session_state.question = question
        st.session_state.answer = ""
        prompt = legal_prompt(question, jurisdiction, category, language)
        with st.status(
            "Loading the local model...",
            expanded=False,
        ):
            try:
                generator = load_model()
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.exception("Local model could not be loaded.")
                st.error(
                    "The local model could not load. Check the Streamlit app logs "
                    "for the cause; the host may need more memory or a Hugging Face "
                    "download token."
                )
                st.caption(f"Technical detail: {type(exc).__name__}")
                generator = None

        if generator is not None:
            st.caption("Model loaded. Generating a concise response; text will appear as it is produced.")
            with st.container(border=True):
                st.markdown("### Your legal information brief")
                try:
                    st.session_state.answer = st.write_stream(
                        generate_answer(prompt, generator)
                    )
                    answer_streamed_this_run = True
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    logger.exception("Local model could not generate a response.")
                    st.error(
                        "The local model could not respond. Check the Streamlit app "
                        "logs for the cause."
                    )
                    st.caption(f"Technical detail: {type(exc).__name__}")

    if st.session_state.answer:
        if not answer_streamed_this_run:
            st.divider()
            st.markdown('<div class="answer-card">', unsafe_allow_html=True)
            st.markdown("### Your legal information brief")
            st.markdown(st.session_state.answer)
            st.markdown('</div>', unsafe_allow_html=True)
        brief = (
            f"Nikhat Legal Information Brief\nGenerated: {datetime.now():%Y-%m-%d %H:%M}\n"
            f"Jurisdiction: {jurisdiction}\nCategory: {category}\n\n"
            f"Question:\n{st.session_state.question}\n\nResponse:\n{st.session_state.answer}\n\n"
            "DISCLAIMER: This is general information, not legal advice."
        )
        st.download_button(
            "Download case brief",
            data=brief,
            file_name="nikhat-legal-information-brief.txt",
            mime="text/plain",
        )

    st.markdown(
        '<div class="disclaimer">For general information only. Laws and procedures vary by jurisdiction and may change over time. Confirm important details with a qualified local lawyer. Using this tool does not create a lawyer–client relationship.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
