# Nikhat Legal Triage Assistant

Nikhat Legal Triage Assistant is a Streamlit MVP that helps users organize a general legal question before speaking with a qualified lawyer. It is designed to feel like a natural extension of the Nikhat Shaikh legal-practice website.

## Features

- Jurisdiction and legal-issue selection
- Plain-language case summaries
- Possible legal areas to investigate
- Practical next steps
- Suggested documents and questions for a lawyer
- Downloadable case-information briefs
- English, Hindi and Urdu response options

## Important limitation

This application provides general legal information only. It is not legal advice, does not predict case outcomes, and does not create a lawyer-client relationship. Laws vary by jurisdiction and change over time. Verify important information with an appropriately qualified lawyer.

Do not enter passwords, financial details, government ID numbers, confidential documents, or unnecessary personal identifying information.

## Technology

- [Streamlit](https://streamlit.io/) for the interface
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/) for inference
- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) as the default open-weight model
- PyTorch and Accelerate for model execution

The model runs on the Streamlit host after it is downloaded. Questions are not sent
to a hosted inference API. The smaller model uses less memory and should be quicker
to load than the previous 1.5B model, but its answers may be less reliable. The
first request downloads the model and can take a few minutes; later requests reuse
the cached model. Answers stream as they are generated and are limited to 90 seconds
or 128 tokens so CPU inference cannot hold a request indefinitely.

No token is required for the public model. If Hugging Face download limits cause
errors, optionally create a Hugging Face read token and set `HF_TOKEN` in the
environment or Streamlit Cloud Secrets. This token is used only to download model
files; inference remains on the Streamlit host. Never commit the token.

## Run locally

From this directory, create and activate a virtual environment:

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
```

Install dependencies:

```cmd
pip install -r requirements.txt
```

Start Streamlit:

```cmd
streamlit run streamlit_app.py
```

The model downloads the first time a user submits a question. For local setup, a
Hugging Face token can be set for the current Command Prompt session with:

```cmd
set HF_TOKEN=hf_your_read_token
```

For Streamlit Community Cloud, open the app's **Settings → Secrets** and add:

```toml
HF_TOKEN = "hf_your_read_token"
```

The token is optional and is for model downloads only. The public Cloud host has
limited resources, so this smaller model is configured to reduce memory use and
latency. If it still exceeds the app's memory limit, use a larger host or run the
app locally; do not increase the model size on the free Cloud host.

## Project files

| File | Purpose |
| --- | --- |
| `streamlit_app.py` | Streamlit UI, prompt, model loading and response generation |
| `requirements.txt` | Python dependencies |
| `Readme.md` | Project documentation |

## Deployment

This app can be deployed on Streamlit Community Cloud or another Python host. Set
the application entry point to `streamlit_app.py` and install from
`requirements.txt`. The model runs locally on that host, so the host must have
enough RAM for PyTorch and the model. The first request downloads the model; later
requests use Streamlit's process-level resource cache.

For production use, add jurisdiction-specific legal sources, retrieval with citations, logging controls, authentication, rate limits, and a lawyer-reviewed evaluation set before relying on the output.

## Existing deployment

The project is available at:

<https://nikhat-website-llm.streamlit.app/>
