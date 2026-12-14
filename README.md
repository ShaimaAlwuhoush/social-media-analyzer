# 🔮 Vibe Check: Social Media Analyzer

A colorful Streamlit web app that reads the "vibe" of social media posts. Paste a single post or upload a whole CSV, and get a summary, sentiment, emotion, and word clouds, all powered by Hugging Face Transformers.

## Features

### ✨ Single Post
- **Summary** with an adjustable length slider (10 to 120 words)
- **Sentiment** with three classes (Positive, Neutral, Negative) and a confidence score
- **Emotion detection** (joy, anger, sadness, fear, surprise, disgust, neutral), English only, can be switched off
- **Automatic language detection**: Arabic posts are routed to a multilingual sentiment model
- Clickable example posts (happy, angry, Arabic)
- Fun reactions: balloons for positive posts, snow for negative ones

### 📊 Batch (CSV)
- Upload a CSV and choose which column contains the posts
- Analyze up to 200 posts at once
- Optional summaries for English posts
- Overall sentiment cards and a bar chart
- **Word clouds**: one for all posts, plus one each for positive, neutral, and negative posts
- Download the results as a CSV

### 🕘 History
- Keeps every single-post analysis from the current session

## Models

| Task | Model |
| --- | --- |
| Summarization (English) | `t5-small` |
| Sentiment (English) | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Sentiment (Arabic and multilingual) | `cardiffnlp/twitter-xlm-roberta-base-sentiment` |
| Emotion (English) | `j-hartmann/emotion-english-distilroberta-base` |

Each model is loaded only when it is first needed and then cached, so the app starts light.

## Project structure

```
.
├── app.py
├── requirements.txt
├── README.md
└── .streamlit/
    └── config.toml     # forces the light theme so the custom styling stays readable
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the models from Hugging Face, so it can take a few minutes.

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `.streamlit/config.toml` to a GitHub repo.
2. Create a new app on [Streamlit Community Cloud](https://streamlit.io/cloud) and point it at `app.py`.
3. If you change dependencies later, reboot the app from **Manage app**.

## Limitations

- **Summaries are English only.** Arabic posts get sentiment analysis but no summary.
- **Emotion detection is English only.**
- **Word clouds skip Arabic posts**, because the default word cloud renders Arabic letters incorrectly.
- **Memory:** the free Streamlit Cloud tier has about 1 GB of RAM. Using every model in one session may exceed it. If the app crashes with an "out of resources" message, turn off emotion detection or avoid mixing English and Arabic in the same session.
- Very long posts are truncated to the models' token limit.

## Built with

[Streamlit](https://streamlit.io), [Hugging Face Transformers](https://huggingface.co/docs/transformers), PyTorch, pandas, matplotlib, and [wordcloud](https://github.com/amueller/word_cloud).
