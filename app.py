import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

@st.cache_resource
def load_models():
    tokenizer = AutoTokenizer.from_pretrained("t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    sentiment = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )
    return tokenizer, model, sentiment

tokenizer, model, sentiment_analyzer = load_models()

def summarize(text):
    inputs = tokenizer(
        "summarize: " + text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    ids = model.generate(
        **inputs,
        max_length=50,
        min_length=25,
        num_beams=4,
        do_sample=False,
    )
    return tokenizer.decode(ids[0], skip_special_tokens=True)

st.title("Social Media Post Summarizer & Sentiment Analyzer")
st.write("This app summarizes social media posts and analyzes their sentiment (Positive or Negative).")

input_text = st.text_area("Enter the social media post below:", "")

if st.button("Analyze"):
    if input_text.strip():
        with st.spinner("Analyzing..."):
            summary = summarize(input_text)
            sentiment = sentiment_analyzer(input_text, truncation=True)[0]["label"]

        st.subheader("Summary of the Post:")
        st.write(summary)

        st.subheader("Sentiment Analysis:")
        st.write(f"Sentiment: **{sentiment}**")
    else:
        st.warning("Please enter some text to analyze.")

st.write("Powered by Hugging Face Transformers 🌟")
