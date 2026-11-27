"""Nikhat Legal Triage Assistant.

Run locally with:
    pip install streamlit transformers torch accelerate
    streamlit run streamlit_app.py

The default model is an open-weight Hugging Face instruct model. The model is
loaded only when the user submits a request, which keeps the app startup fast.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


st.set_page_config(
    page_title="Nikhat Legal Triage",
    page_icon="⚖️",
    layout="wide",
)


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

Use this response structure:
1. Plain-language summary
2. Relevant legal areas to investigate (not a definitive conclusion)
3. Practical next steps
4. Documents or evidence to collect
5. Questions to ask a lawyer
6. Important uncertainties and safety note

Jurisdiction: {jurisdiction}
Issue category: {category}
Preferred language: {language}
User's description:
{question}
"""


@st.cache_resource(show_spinner=False)
def load_model() -> Any:
    """Load the open-weight model once per Streamlit process."""
    from transformers import pipeline

    return pipeline(
        "text-generation",
        model=MODEL_ID,
        device_map="auto",
        torch_dtype="auto",
    )


def generate_answer(prompt: str) -> str:
    """Generate an answer with the local model."""
    generator = load_model()
    result = generator(
        prompt,
        max_new_tokens=700,
        do_sample=True,
        temperature=0.25,
        top_p=0.9,
        return_full_text=False,
    )
    return result[0]["generated_text"].strip()


def demo_answer(question: str, jurisdiction: str, category: str) -> str:
    """Give a transparent fallback when ML dependencies/model loading fail."""
    return f"""### Model unavailable

The local open-weight model could not be loaded. Your request was recorded only
in this browser session:

- **Jurisdiction:** {jurisdiction}
- **Category:** {category}
- **Question:** {question}

Install the dependencies shown in the sidebar and try again. Do not treat this
placeholder as legal advice. For an urgent matter, contact a qualified lawyer
or the appropriate local authority.
"""


def main() -> None:
    st.title("⚖️ Nikhat Legal Triage Assistant")
    st.caption("Understand your situation before speaking with a qualified lawyer.")

    with st.sidebar:
        st.header("Case details")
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
        st.info(
            "Privacy tip: avoid names, addresses, account numbers, passwords, "
            "and other identifying details. This tool is not a substitute for a lawyer."
        )
        st.caption(f"Open-weight model: `{MODEL_ID}`")

    if "answer" not in st.session_state:
        st.session_state.answer = ""
    if "question" not in st.session_state:
        st.session_state.question = ""

    question = st.text_area(
        "Describe what happened",
        value=st.session_state.question,
        height=180,
        placeholder=(
            "Example: My landlord is refusing to return my security deposit. "
            "What facts and documents should I prepare?"
        ),
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        submitted = st.button("Analyze my situation", type="primary", use_container_width=True)
    with col2:
        if st.button("Clear", use_container_width=True):
            st.session_state.answer = ""
            st.session_state.question = ""
            st.rerun()

    if submitted:
        if len(question.strip()) < 20:
            st.warning("Please provide at least a little more context so the assistant can help.")
            return

        st.session_state.question = question
        prompt = legal_prompt(question, jurisdiction, category, language)
        with st.spinner("Preparing a general-information response..."):
            try:
                st.session_state.answer = generate_answer(prompt)
            except Exception as error:
                st.session_state.answer = demo_answer(question, jurisdiction, category)
                st.warning(
                    "The local model could not be loaded. See the fallback response below. "
                    f"Technical detail: `{type(error).__name__}`"
                )

    if st.session_state.answer:
        st.divider()
        st.subheader("Your legal information brief")
        st.markdown(st.session_state.answer)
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

    st.divider()
    st.caption(
        "Nikhat provides general legal information only. Laws vary by jurisdiction and "
        "change over time. Verify important information with an appropriately qualified lawyer."
    )


if __name__ == "__main__":
    main()
