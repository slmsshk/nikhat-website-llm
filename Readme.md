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
- [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) as the default open-weight model
- PyTorch and Accelerate for model execution

The model runs locally after it is downloaded. No API key is required by the application.
For higher Hugging Face Hub rate limits, optionally set an `HF_TOKEN` environment
variable before starting Streamlit. On Streamlit Community Cloud, add `HF_TOKEN`
to the app's Secrets settings. Do not commit the token to this repository.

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

The model downloads the first time a user submits a question. The first response can take longer and needs several GB of available memory.

## Project files

| File | Purpose |
| --- | --- |
| `streamlit_app.py` | Streamlit UI, prompt, model loading and response generation |
| `requirements.txt` | Python dependencies |
| `Readme.md` | Project documentation |

## Deployment

This app can be deployed on Streamlit Community Cloud or another Python host. Set the application entry point to `streamlit_app.py` and install from `requirements.txt`. A host with sufficient RAM is recommended because the default model is loaded locally.

For production use, add jurisdiction-specific legal sources, retrieval with citations, logging controls, authentication, rate limits, and a lawyer-reviewed evaluation set before relying on the output.

## Existing deployment

The project is available at:

<https://nikhat-website-llm.streamlit.app/>
