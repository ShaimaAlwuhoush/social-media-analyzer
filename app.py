import streamlit as st
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

st.set_page_config(page_title="Vibe Check", page_icon="🔮", layout="wide")

# ---------- Funky styling ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');

html, body, .stApp, .stApp * { font-family: 'Poppins', sans-serif; }

.stApp {
    background: linear-gradient(-45deg, #ff6ec4, #7873f5, #4adede, #ffd166);
    background-size: 400% 400%;
    animation: gradientShift 14s ease infinite;
}
@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.block-container {
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(14px);
    border-radius: 28px;
    padding: 2.5rem 2.5rem !important;
    margin-top: 2rem;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.25);
    border: 2px solid rgba(255, 255, 255, 0.6);
}
header[data-testid="stHeader"] { background: transparent; }

.block-container h1, .block-container h2, .block-container h3,
.block-container p, .block-container label { color: #1f2937; }

/* Gradient title */
.fancy-title {
    font-size: 3.2rem; font-weight: 800; line-height: 1.1; margin: 0;
    background: linear-gradient(90deg, #ff4b8b, #7873f5, #00c2c7);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.fancy-sub { font-size: 1.1rem; color: #4b5563; margin-bottom: 1rem; }

/* Buttons: gradient + WHITE text (fixes the unreadable labels) */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #ff4b8b, #7873f5) !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.6rem 1.4rem !important;
    box-shadow: 0 4px 14px rgba(120, 115, 245, 0.45);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-3px) scale(1.04);
    box-shadow: 0 8px 22px rgba(255, 75, 139, 0.5);
}
.stButton > button p, .stDownloadButton > button p,
.stButton > button span, .stDownloadButton > button span {
    color: #ffffff !important; font-weight: 600;
}

/* Text area */
.stTextArea textarea {
    border-radius: 16px; border: 2px solid #c4b5fd;
    background: #ffffff; color: #1f2937;
}
.stTextArea textarea:focus { border-color: #ff4b8b; box-shadow: 0 0 0 3px rgba(255,75,139,.2); }

/* Tabs */
.stTabs [data-baseweb="tab"] p { font-weight: 600; font-size: 1.05rem; }

/* Result cards */
.result-card {
    background: #ffffff; border-radius: 24px; padding: 1.4rem 1rem;
    text-align: center; border-top: 8px solid var(--c);
    box-shadow: 0 8px 24px rgba(0,0,0,0.12);
    animation: popIn 0.5s cubic-bezier(.2,1.6,.4,1);
}
@keyframes popIn { from { transform: scale(0.6); opacity: 0; } to { transform: scale(1); opacity: 1; } }
.result-card .emoji { font-size: 4rem; line-height: 1.1; animation: bob 2s ease-in-out infinite; }
@keyframes bob { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-8px); } }
.result-card .kind { font-size: 0.8rem; letter-spacing: 2px; text-transform: uppercase; color: #6b7280; }
.result-card .label { font-size: 1.8rem; font-weight: 800; color: var(--c); }
.result-card .bar { height: 10px; background: #e5e7eb; border-radius: 99px; margin: 0.7rem 1rem 0.3rem; overflow: hidden; }
.result-card .bar div { height: 100%; background: var(--c); border-radius: 99px; }
.result-card .score { font-size: 0.85rem; color: #6b7280; }
.quip { text-align: center; font-size: 1.2rem; font-weight: 600; margin-top: 1rem; color: #4b5563; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------- Look-up tables ----------
SENTIMENT_STYLE = {
    "positive": ("😍", "#22c55e", "Main character energy! ✨"),
    "neutral": ("😐", "#6b7280", "Just the facts, no feelings. 📰"),
    "negative": ("😡", "#ef4444", "Yikes, someone needs a hug. 🫂"),
}
EMOTION_STYLE = {
    "joy": ("😂", "#f59e0b"),
    "anger": ("🤬", "#dc2626"),
    "sadness": ("😭", "#3b82f6"),
    "fear": ("😱", "#8b5cf6"),
    "surprise": ("🤯", "#ec4899"),
    "disgust": ("🤢", "#84cc16"),
    "neutral": ("😶", "#6b7280"),
}


# ---------- Models (each loads only when first needed) ----------
@st.cache_resource
def load_summarizer():
    tok = AutoTokenizer.from_pretrained("t5-small")
    mdl = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    return tok, mdl


@st.cache_resource
def load_en_sentiment():
    return pipeline("text-classification", model="cardiffnlp/twitter-roberta-base-sentiment-latest")


@st.cache_resource
def load_ar_sentiment():
    return pipeline("text-classification", model="cardiffnlp/twitter-xlm-roberta-base-sentiment")


@st.cache_resource
def load_emotion():
    return pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")


# ---------- Helpers ----------
def is_arabic(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum("\u0600" <= c <= "\u06FF" for c in letters)
    return arabic / len(letters) > 0.5


def summarize(text, min_len, max_len):
    if len(text.split()) <= min_len:
        return text
    tok, mdl = load_summarizer()
    inputs = tok("summarize: " + text, return_tensors="pt", truncation=True, max_length=512)
    ids = mdl.generate(**inputs, max_length=max_len, min_length=min_len, num_beams=4, do_sample=False)
    return tok.decode(ids[0], skip_special_tokens=True)


def analyze_sentiment(texts):
    results = [None] * len(texts)
    ar_set = {i for i, t in enumerate(texts) if is_arabic(t)}
    ar_idx = sorted(ar_set)
    en_idx = [i for i in range(len(texts)) if i not in ar_set]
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


def result_card(kind, emoji, label, score, color):
    html = (
        f'<div class="result-card" style="--c:{color}">'
        f'<div class="emoji">{emoji}</div>'
        f'<div class="kind">{kind}</div>'
        f'<div class="label">{label}</div>'
        f'<div class="bar"><div style="width:{score * 100:.0f}%"></div></div>'
        f'<div class="score">{score:.0%} confident</div>'
        f"</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def set_example(text):
    st.session_state["post_text"] = text


# ---------- State ----------
if "history" not in st.session_state:
    st.session_state["history"] = []

# ---------- Header ----------
st.markdown('<p class="fancy-title">🔮 Vibe Check</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="fancy-sub">Paste a post and I\'ll read the room: summary, sentiment, emotion. '
    "Or drop a whole CSV and watch the vibes pile up.</p>",
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_history = st.tabs(["✨ Single Post", "📊 Batch (CSV)", "🕘 History"])

# ================= TAB 1 =================
with tab_single:
    st.caption("Not sure what to write? Tap an example:")
    ex1, ex2, ex3, _ = st.columns([1, 1, 1, 3])
    ex1.button(
        "😍 Happy",
        on_click=set_example,
        args=("Just got my graduation photos back and I'm absolutely in love with them! "
              "Thank you to everyone who came to celebrate with me, this was the best day ever.",),
    )
    ex2.button(
        "😡 Angry",
        on_click=set_example,
        args=("Waited two hours for my order and it arrived cold and wrong. "
              "Terrible service, I will never order from this place again.",),
    )
    ex3.button(
        "🇯🇴 Arabic",
        on_click=set_example,
        args=("الخدمة كانت ممتازة والموظفين محترمين جدا، أنصح الجميع بالتجربة",),
    )

    input_text = st.text_area("Your post:", key="post_text", height=150, placeholder="Type or paste something here...")

    c1, c2 = st.columns([2, 1])
    min_len, max_len = c1.slider("Summary length (words)", 10, 120, (25, 50))
    use_emotion = c2.checkbox("Detect emotion (English only)", value=True)

    if st.button("🚀 Analyze", type="primary"):
        if not input_text.strip():
            st.warning("Write something first! 👀")
        else:
            arabic = is_arabic(input_text)
            with st.spinner("Reading the vibes... (first run downloads the models)"):
                sent = analyze_sentiment([input_text])[0]
                emo = None
                if use_emotion and not arabic:
                    emo = load_emotion()(input_text, truncation=True, max_length=512)[0]
                summary = None if arabic else summarize(input_text, min_len, max_len)

            s_label = sent["label"].lower()
            s_emoji, s_color, quip = SENTIMENT_STYLE.get(s_label, ("🤔", "#6b7280", ""))

            cols = st.columns(3 if emo else 2)
            with cols[0]:
                result_card("Language", "🌍", "Arabic" if arabic else "English", 1.0, "#7873f5")
            with cols[1]:
                result_card("Sentiment", s_emoji, s_label.title(), sent["score"], s_color)
            if emo:
                e_emoji, e_color = EMOTION_STYLE.get(emo["label"].lower(), ("🤔", "#6b7280"))
                with cols[2]:
                    result_card("Emotion", e_emoji, emo["label"].title(), emo["score"], e_color)

            st.markdown(f'<p class="quip">{quip}</p>', unsafe_allow_html=True)

            st.subheader("📝 Summary")
            if arabic:
                st.info("Summaries are English-only for now, but sentiment works in Arabic! 🇯🇴")
            else:
                st.success(summary)

            if s_label == "positive":
                st.balloons()
            elif s_label == "negative":
                st.snow()

            st.session_state["history"].append(
                {
                    "Post": input_text[:100] + ("..." if len(input_text) > 100 else ""),
                    "Sentiment": f"{s_emoji} {s_label.title()}",
                    "Confidence": f"{sent['score']:.0%}",
                    "Emotion": f"{e_emoji} {emo['label'].title()}" if emo else "-",
                }
            )

# ================= TAB 2 =================
with tab_batch:
    st.write("Upload a CSV with one post per row 📂")
    file = st.file_uploader("CSV file", type=["csv"])

    if file is not None:
        try:
            df = pd.read_csv(file)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()

        st.dataframe(df.head(), use_container_width=True)
        column = st.selectbox("Which column has the posts?", df.columns)
        max_rows = st.slider("Max rows to analyze", 5, 200, 50)
        do_summary = st.checkbox("Also summarize English posts (slower)", value=False)

        if st.button("🚀 Analyze all", type="primary"):
            posts = df[column].dropna().astype(str).head(max_rows).tolist()
            with st.spinner(f"Reading the vibes of {len(posts)} posts..."):
                sents = analyze_sentiment(posts)
                out = pd.DataFrame(
                    {
                        "Post": posts,
                        "Sentiment": [s["label"].title() for s in sents],
                        "Confidence": [round(s["score"], 3) for s in sents],
                    }
                )
                if do_summary:
                    out["Summary"] = ["-" if is_arabic(p) else summarize(p, 10, 40) for p in posts]

            st.subheader("🎨 Overall vibe")
            counts = out["Sentiment"].str.lower().value_counts()
            total = max(len(out), 1)
            cols = st.columns(3)
            for col, key in zip(cols, ["positive", "neutral", "negative"]):
                emoji, color, _ = SENTIMENT_STYLE[key]
                n = int(counts.get(key, 0))
                with col:
                    result_card(key.title(), emoji, str(n), n / total, color)

            st.bar_chart(counts)

            st.subheader("📋 Results")
            st.dataframe(out, use_container_width=True)
            st.download_button(
                "⬇️ Download results (CSV)",
                out.to_csv(index=False).encode("utf-8-sig"),
                file_name="vibe_check_results.csv",
                mime="text/csv",
            )

# ================= TAB 3 =================
with tab_history:
    if st.session_state["history"]:
        st.dataframe(pd.DataFrame(st.session_state["history"]), use_container_width=True)
        if st.button("🗑️ Clear history"):
            st.session_state["history"] = []
            st.rerun()
    else:
        st.write("Nothing here yet. Analyze a post and it shows up here 👻")

st.markdown("<p style='text-align:center'>Powered by Hugging Face Transformers 🌟</p>", unsafe_allow_html=True)
