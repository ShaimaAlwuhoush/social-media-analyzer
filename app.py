import streamlit as st
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

st.set_page_config(page_title="Social Media Analyzer", page_icon="📝", layout="wide")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        background-attachment: fixed;
    }
    .block-container {
        background: rgba(255, 255, 255, 0.93);
        border-radius: 20px;
        padding: 2.5rem 2rem !important;
        margin-top: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
    }
    .block-container h1, .block-container h2, .block-container h3,
    .block-container p, .block-container label,
    .block-container [data-testid="stMetric"] * {
        color: #1f2937 !important;
    }
    header[data-testid="stHeader"] { background: transparent; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Models (each loads only when first needed) ----------
@st.cache_resource
def load_summarizer():
    tok = AutoTokenizer.from_pretrained("t5-small")
    mdl = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    return tok, mdl


@st.cache_resource
def load_en_sentiment():
    return pipeline(
        "text-classification",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    )


@st.cache_resource
def load_ar_sentiment():
    return pipeline(
        "text-classification",
        model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
    )


@st.cache_resource
def load_emotion():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
    )


# ---------- Helpers ----------
def is_arabic(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum("\u0600" <= c <= "\u06FF" for c in letters)
    return arabic / len(letters) > 0.5


def summarize(text, min_len, max_len):
    # Very short posts don't need summarizing
    if len(text.split()) <= min_len:
        return text
    tok, mdl = load_summarizer()
    inputs = tok("summarize: " + text, return_tensors="pt", truncation=True, max_length=512)
    ids = mdl.generate(
        **inputs,
        max_length=max_len,
        min_length=min_len,
        num_beams=4,
        do_sample=False,
    )
    return tok.decode(ids[0], skip_special_tokens=True)


def analyze_sentiment(texts):
    """Returns a list of {'label', 'score'} dicts, routing Arabic and English to the right model."""
    results = [None] * len(texts)
    ar_idx = [i for i, t in enumerate(texts) if is_arabic(t)]
    en_idx = [i for i in range(len(texts)) if i not in set(ar_idx)]

    kwargs = dict(truncation=True, max_length=512, batch_size=8)
    if en_idx:
        out = load_en_sentiment()([texts[i] for i in en_idx], **kwargs)
        for i, r in zip(en_idx, out):
            results[i] = r
    if ar_idx:
        out = load_ar_sentiment()([texts[i] for i in ar_idx], **kwargs)
        for i, r in zip(ar_idx, out):
            results[i] = r
    return results


def set_example(text):
    st.session_state["post_text"] = text


# ---------- State ----------
if "history" not in st.session_state:
    st.session_state["history"] = []

# ---------- Header ----------
st.title("📝 Social Media Analyzer")
st.write("Summarize posts, detect sentiment and emotion, and analyze whole CSV files at once.")

tab_single, tab_batch, tab_history = st.tabs(["Single Post", "Batch (CSV)", "History"])

# ================= TAB 1: Single post =================
with tab_single:
    st.caption("Try an example:")
    ex1, ex2, ex3 = st.columns(3)
    ex1.button(
        "😍 Positive",
        on_click=set_example,
        args=("Just got my graduation photos back and I'm absolutely in love with them! "
              "Thank you to everyone who came to celebrate with me, this was the best day ever.",),
    )
    ex2.button(
        "😡 Negative",
        on_click=set_example,
        args=("Waited two hours for my order and it arrived cold and wrong. "
              "Terrible service, I will never order from this place again.",),
    )
    ex3.button("🇯🇴 Arabic", on_click=set_example, args=("الخدمة كانت ممتازة والموظفين محترمين جدا، أنصح الجميع بالتجربة",))

    input_text = st.text_area("Enter the social media post:", key="post_text", height=150)

    c1, c2 = st.columns([2, 1])
    min_len, max_len = c1.slider("Summary length (words)", 10, 120, (25, 50))
    use_emotion = c2.checkbox("Detect emotion (English only)", value=True)

    if st.button("Analyze", type="primary"):
        if not input_text.strip():
            st.warning("Please enter some text to analyze.")
        else:
            arabic = is_arabic(input_text)
            with st.spinner("Analyzing... (first run downloads the models)"):
                sent = analyze_sentiment([input_text])[0]
                emo = None
                if use_emotion and not arabic:
                    emo = load_emotion()(input_text, truncation=True, max_length=512)[0]
                summary = None if arabic else summarize(input_text, min_len, max_len)

            col1, col2, col3 = st.columns(3)
            col1.metric("Language", "Arabic" if arabic else "English")
            col2.metric("Sentiment", sent["label"].title(), f"{sent['score']:.0%} confidence", delta_color="off")
            if emo:
                col3.metric("Emotion", emo["label"].title(), f"{emo['score']:.0%} confidence", delta_color="off")

            st.subheader("Summary")
            if arabic:
                st.info("Summarization is English-only for now. Sentiment works for Arabic.")
            else:
                st.write(summary)

            st.session_state["history"].append(
                {
                    "Post": input_text[:100] + ("..." if len(input_text) > 100 else ""),
                    "Sentiment": sent["label"].title(),
                    "Confidence": f"{sent['score']:.0%}",
                    "Emotion": emo["label"].title() if emo else "-",
                }
            )

# ================= TAB 2: Batch =================
with tab_batch:
    st.write("Upload a CSV with one post per row.")
    file = st.file_uploader("CSV file", type=["csv"])

    if file is not None:
        try:
            df = pd.read_csv(file)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()

        st.dataframe(df.head(), use_container_width=True)
        column = st.selectbox("Which column contains the posts?", df.columns)
        max_rows = st.slider("Max rows to analyze", 5, 200, 50)
        do_summary = st.checkbox("Also summarize English posts (slower)", value=False)

        if st.button("Analyze all", type="primary"):
            posts = df[column].dropna().astype(str).head(max_rows).tolist()
            with st.spinner(f"Analyzing {len(posts)} posts..."):
                sents = analyze_sentiment(posts)
                out = pd.DataFrame(
                    {
                        "Post": posts,
                        "Sentiment": [s["label"].title() for s in sents],
                        "Confidence": [round(s["score"], 3) for s in sents],
                    }
                )
                if do_summary:
                    out["Summary"] = [
                        "-" if is_arabic(p) else summarize(p, 10, 40) for p in posts
                    ]

            st.subheader("Sentiment distribution")
            counts = out["Sentiment"].value_counts()
            st.bar_chart(counts)

            st.subheader("Results")
            st.dataframe(out, use_container_width=True)
            st.download_button(
                "⬇️ Download results (CSV)",
                out.to_csv(index=False).encode("utf-8-sig"),
                file_name="analysis_results.csv",
                mime="text/csv",
            )

# ================= TAB 3: History =================
with tab_history:
    if st.session_state["history"]:
        st.dataframe(pd.DataFrame(st.session_state["history"]), use_container_width=True)
        if st.button("Clear history"):
            st.session_state["history"] = []
            st.rerun()
    else:
        st.write("No analyses yet. Analyze a post and it will show up here.")

st.write("Powered by Hugging Face Transformers 🌟")
