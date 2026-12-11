# KLU-GPT — University Knowledge Assistant

A college assignment implementing retrieval-augmented generation (RAG) over a small university FAQ dataset. This is an independent educational project, not an official KL University service.

## Online deployment (Streamlit Community Cloud)

1. Sign in at https://share.streamlit.io/ with GitHub and authorize access to this repository.
2. Create an app from `joseph00897/KLU-GPT`, branch `main`, entrypoint `app.py`. Select Python 3.12 in Advanced settings if available.
3. Open the resulting app URL. Select Full RAG and enter your personal Groq API key in the password field.
4. Expand **Assignment evaluation · 19 test questions**, select **Run 19 tests**, and download the actual CSV report. Capture screenshots of full RAG results.
5. For public hosting, keep the server key unset so viewers supply their own. Never commit API keys. For private trusted deployments only, an optional server key can be enabled using environment variables `GROQ_API_KEY` and `KLU_ALLOW_SERVER_KEY=true`; this shares the server quota and is not recommended for public apps.

Deployment and live test results are pending until an authorized hosting account and a valid API key are available. The first embedding-model download requires internet and sufficient RAM.

## Start here: Windows setup

Use Python **3.11 or 3.12** (recommended for package compatibility), internet access, and a Groq API key. Open PowerShell inside the extracted `KLU-GPT` folder. If Python 3.12 is not installed, get it from https://www.python.org/downloads/ before proceeding.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

1. Create an API key at https://console.groq.com/keys (account and applicable limits required).
2. Open `.env` in Notepad and set `GROQ_API_KEY=your_actual_key`, and set `KLU_ALLOW_SERVER_KEY=true` for local/private use, or paste the key in the app sidebar. Never share or submit a real key.
3. Start the application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the localhost URL printed in the terminal (normally `http://localhost:8501`). The initial Sentence Transformers model download needs internet and may take several minutes. CPU is sufficient. The default model is `openai/gpt-oss-20b`; if unavailable on your Groq account, select a supported open-weight model with JSON output support from https://console.groq.com/docs/models and change the model ID in the sidebar and evaluation command.

### macOS/Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
.venv/bin/python -m streamlit run app.py
```

### Offline preview (no Groq key)

With the requirements installed, select Offline preview in the Streamlit sidebar. For a lighter alternative, install only `requirements-preview.txt` and run `python preview.py`, then open `http://127.0.0.1:8765`. The preview accepts exact FAQ questions and refuses all other questions, including paraphrases. It is **not** the full assignment RAG engine. Screenshots supplied in this package show the standalone offline preview, with real answers from its Python backend; browser automation used a local bridge because HTTP navigation was blocked in the build environment.

## Architecture

```mermaid
flowchart TD
  A[CSV or JSON] --> B[Pandas cleaning]
  B --> C[One text chunk per FAQ]
  C --> D[MiniLM sentence embeddings]
  D --> E[FAISS cosine similarity index]
  Q[User question] --> F[Query embedding]
  F --> E
  E --> G[Top-k context above threshold]
  G --> H{Eligible records?}
  H -->|No| I[Required refusal]
  H -->|Yes| J[Groq open-weight LLM]
  J --> K[Validate JSON and exact source answer]
  K --> L[Grounded answer or refusal]
  L --> M[Streamlit chat and citations]
  I --> M
```

The default semantic mode uses normalized embeddings with FAISS inner product (equivalent to cosine similarity), top-k=3, and an initial similarity threshold of 0.43. Tune the threshold using the supplied test cases. The LLM receives only the eligible context and current question, not general chat history, and returns JSON with a source ID and a verbatim answer. The application checks the source ID and exact answer against the retrieved records. This conservative extractive-generation design prevents novel facts from appearing in the response, but a model may still select an irrelevant existing record or refuse a valid question. It is not a guarantee of factual relevance. Similarity is not a probability or confidence score. Multi-record synthesis is deliberately not implemented. Conversation history is for display; ask self-contained questions.

## Dataset

`data/college_faq.csv` contains 28 curated, paraphrased FAQ records in five categories: university, admissions, academics, library and student life. Each row has an ID, category, question, answer and source URL. The information was assembled from publicly indexed university pages and search excerpts on 11 December 2026; some pages could not be fetched directly in this environment, so verify current official details before relying on them. This is a curated teaching dataset, not an official downloadable university FAQ export. No student records or private information are included. Fees, personal data and time-sensitive schedules are intentionally excluded.

Supported custom dataset formats: CSV with `question,answer` columns, or a JSON array of objects with those fields. Optional: `id,category,source`. Blank and duplicate records are removed. Use only public/non-sensitive content, since retrieved text and user questions are sent to the chosen Groq service. Limit 5,000 usable rows and 10 MB uploads.

Main public sources: https://klef.net.in/ ; https://klef.net.in/admissions/index.html ; https://klef.net.in/csa/index.html ; https://library.kluniversity.in/ ; https://sac.kluniversity.in/ and its club, contact, activity and publication pages. Individual URLs are preserved in the dataset.

## Evaluation and screenshots

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --live
```

The last command requires a valid key in `.env` and an available embedding model and Groq model. It creates `test_report_live.csv` with actual responses, not pre-filled results. For an alternative model use `--model MODEL_ID`. Run the Streamlit app in full RAG mode and capture screenshots of a factual question, paraphrased question and unrelated question for the final college submission. Keep the API key masked. Review all live results and tune threshold if necessary.

### Verified in the build environment

- Python syntax compilation: passed.
- Eight unit-test groups: passed (including all 28 exact FAQ questions, cleaning, JSON loading, top-k retrieval and response validation).
- Offline evaluation: 15/19 correct — 10/10 factual, 5/5 unsupported, 0/4 paraphrased (deliberate offline limitation).
- The `grounded` column means the answer is copied from a source or is a refusal. `correct` means the response matches the expected answer. A refusal of an answerable question is grounded in this limited sense but incorrect.
- Three actual browser screenshots of the offline UI are included.
- NOT verified: live Sentence Transformers download, FAISS retrieval, Groq generation, full Streamlit runtime or live paraphrase accuracy. Dependency installation and network access were blocked during development; no Groq key was available. Do not report these as passed until running the live checks.

## File guide

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface and controls |
| `rag_engine.py` | Cleaning, embeddings, retrieval, prompting, validation |
| `data/college_faq.csv` | Source FAQ dataset with citations |
| `preview.py` | Local standalone offline chatbot |
| `evaluate.py` | Repeatable evaluation (offline or live) |
| `test_report.csv` | Actual 19-case offline evaluation |
| `tests/test_engine.py` | Unit tests |
| `tests/unit_test_results.txt` | Actual test output |
| `screenshots/` | Three offline preview screenshots |
| `PROJECT_REPORT.md` | Short technical assignment report |
| `requirements.txt` | Full dependencies |
| `.env.example` | API configuration template |

## Troubleshooting

- `No module named ...`: use the same virtual-environment Python for installation and launch.
- FAISS installation issue: use a 64-bit Python 3.11/3.12 environment; see https://pypi.org/project/faiss-cpu/.
- Unauthorized or rate-limited: verify the key, account quota and model availability. Never paste the key into a report.
- All answers refused: inspect retrieved candidates, verify data, and tune similarity threshold using tests; do not blindly lower it.
- Streamlit cannot download model: check internet access or choose the offline preview temporarily.
