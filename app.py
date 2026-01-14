import streamlit as st
import nltk
from nltk.util import ngrams
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter
import re
import time
import nltk

# REQUIRED for NLTK >= 3.8
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)


# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Phrase Extraction Pro",
    layout="wide"
)

# ------------------ CSS ------------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
    color: white;
}
.title {
    font-size: 3rem;
    font-weight: 800;
    text-align: center;
}
.subtitle {
    text-align: center;
    opacity: 0.7;
    margin-bottom: 2em;
}
.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.4);
}
.metric {
    font-size: 1.6rem;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ------------------ FUNCTIONS ------------------
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    return [word for word in tokens if word not in stop_words and len(word) > 2]

def extract_phrases(tokens, n_range=(2,4)):
    phrases = []
    for n in range(n_range[0], n_range[1] + 1):
        phrases.extend([' '.join(gram) for gram in ngrams(tokens, n)])
    return phrases

def show_loader():
    with st.spinner("Extracting phrases..."):
        time.sleep(1)

# ------------------ HEADER ------------------
st.markdown('<div class="title">🧠 Phrase Extraction Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Automatically extract meaningful phrases from text</div>', unsafe_allow_html=True)

# ------------------ INPUT ------------------
text_input = st.text_area("Paste your text here", height=280)

top_k = st.slider("Number of top phrases to show", 5, 50, 20)

if st.button("✨ Extract Phrases"):
    if text_input.strip():
        show_loader()

        tokens = preprocess_text(text_input)
        phrases = extract_phrases(tokens)
        phrase_counts = Counter(phrases)
        top_phrases = phrase_counts.most_common(top_k)

        # ------------------ STATS ------------------
        col1, col2, col3 = st.columns(3)
        col1.markdown(f"<div class='card'><div class='metric'>{len(tokens)}</div>Words</div>", unsafe_allow_html=True)
        col2.markdown(f"<div class='card'><div class='metric'>{len(phrases)}</div>Phrases</div>", unsafe_allow_html=True)
        col3.markdown(f"<div class='card'><div class='metric'>{len(top_phrases)}</div>Top Results</div>", unsafe_allow_html=True)

        # ------------------ OUTPUT ------------------
        st.subheader("🔑 Extracted Key Phrases")

        result_text = ""
        for phrase, count in top_phrases:
            st.write(f"**{phrase}** — {count}")
            result_text += f"{phrase} ({count})\n"

        st.download_button(
            label="⬇️ Download Phrases",
            data=result_text,
            file_name="phrases.txt",
            mime="text/plain"
        )
    else:
        st.warning("Please enter some text.")
