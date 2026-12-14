# Vibe Check: Social Media Post Analyzer

A Streamlit web app that reads social media posts and reports their summary, sentiment, and emotion. It works on a single post or on a whole CSV file, and it supports Arabic as well as English.

## Features

- **Single post:** language detection, sentiment with a confidence score, emotion, and a short summary
- **Batch (CSV):** sentiment counts for up to 200 posts, a bar chart, word clouds (all / positive / neutral / negative), and a downloadable results CSV
- **History:** the posts analyzed in the current session
- **Arabic support:** Arabic posts are detected automatically and routed to a multilingual sentiment model

## Models (Hugging Face)

| Task | Model | Languages |
|---|---|---|
| Summarization | `t5-small` | English |
| Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` | English |
| Sentiment | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Arabic |
| Emotion | `j-hartmann/emotion-english-distilroberta-base` | English |

Summaries, emotion detection, and word clouds are English-only for now. Sentiment works in both languages.

## Project structure

```
app.py               Streamlit app (logic and layout)
styles/theme.css     Fonts, cards, buttons, tabs
styles/background.css  Animated space background (stars, shooting star)
requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the models from Hugging Face, so it can take a few minutes.
