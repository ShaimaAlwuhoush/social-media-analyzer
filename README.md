# Social Media Post Summarizer & Sentiment Analyzer

A small Streamlit web app that takes a social media post and returns a short summary and its sentiment (Positive or Negative), using Hugging Face Transformers.

- **Summarization:** `t5-small` (summary of 25 to 50 tokens)
- **Sentiment:** the default `sentiment-analysis` pipeline from Transformers (English)

The models are trained for English, so the app currently works with English text only.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the models from Hugging Face.
