# Finance Document Q&A (RAG)

A chatbot that answers questions about annual reports, earnings releases and filings, citing the file and page behind each answer.

**Stack:** LangChain, FAISS, BGE-small embeddings (local, free), Groq `gpt-oss-120b`, Streamlit

**Live demo:** _add link after deploying_

## How it works
1. PDFs are parsed page by page, keeping file name and page number
2. Text is split into overlapping chunks and embedded with `bge-small-en-v1.5`
3. FAISS retrieves passages with MMR, to reduce near-duplicate results
4. The LLM answers only from those passages, cites them as `[n]`, and is told to decline if the answer is absent

## Run locally
Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # add a key from https://console.groq.com/keys
streamlit run app.py
```

Put your documents in `data/` (and delete the fictional sample), or upload them in the sidebar.

## Evaluate
Add questions to `eval/questions.csv`: the question, a short string a correct answer must contain, and the source file (blank for questions the bot should decline).

```bash
python eval/evaluate.py --retrieval-only --chunk-size 500 -k 5   # free, no API calls
python eval/evaluate.py --chunk-size 1000 -k 5                   # end-to-end accuracy
```

Tune on retrieval hit rate first, then run end-to-end on the best configs. Groq's free tier has tight daily limits; the script saves progress, so rerun it to resume.

Scoring is a string match. Read the results file before quoting a number, since a wrong answer can contain the right string. Keep some questions aside for the final score so you aren't reporting accuracy on the set you tuned on.

## Deploy on Streamlit Community Cloud
1. Push this folder to a public GitHub repo (only include documents you can publish)
2. At https://share.streamlit.io choose **Create app**, select the repo and `app.py`
3. Under **Advanced settings > Secrets**, add `GROQ_API_KEY = "your_key"`
4. Deploy and paste the URL above

## Limitations
- Scanned PDFs need OCR first
- Complex tables can lose structure in text extraction
- No conversation memory: each question is answered independently
- Not financial advice
