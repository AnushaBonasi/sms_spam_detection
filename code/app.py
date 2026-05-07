import nltk
import os

# Download NLTK data at startup
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(page_title="SMS Spam Detector", page_icon="📱", layout="centered")

st.title("📱 SMS Spam Detection System")
st.markdown("#### MCA Final Year Project")
st.divider()

# ── Preprocess Function ──────────────────────────────────────
def preprocess(text):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    text = re.sub('[^a-zA-Z]', ' ', str(text)).lower()
    words = [ps.stem(w) for w in text.split() if w not in stop_words]
    return ' '.join(words)

# ── Load Model ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    # Try multiple possible paths
    possible_paths = [
        'models/best_model.pkl',
        'code/models/best_model.pkl',
        os.path.join(os.path.dirname(__file__), 'models', 'best_model.pkl')
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return joblib.load(path)
    return None

model = load_model()

if model is None:
    st.error("⚠️ Model file not found. Please make sure best_model.pkl is in the models/ folder.")
    st.info("Run main.py first to train and save the model.")
    st.stop()
else:
    st.success("✅ Model loaded successfully!")

# ── Input UI ─────────────────────────────────────────────────
st.subheader("Enter an SMS message to classify:")
user_input = st.text_area("Message", height=150, placeholder="Type your SMS here...")

if st.button("🔍 Detect Spam", use_container_width=True):
    if not user_input.strip():
        st.warning("Please enter a message first.")
    else:
        cleaned = preprocess(user_input)
        prediction = model.predict([cleaned])[0]
        prob = model.predict_proba([cleaned])[0]

        st.divider()
        if prediction == 1:
            st.error("🚨 SPAM Detected!")
            st.metric("Spam Confidence", f"{prob[1]*100:.1f}%")
        else:
            st.success("✅ HAM — Legitimate message!")
            st.metric("Ham Confidence", f"{prob[0]*100:.1f}%")

        with st.expander("See preprocessed text"):
            st.code(cleaned)

st.divider()
st.caption("Built with Scikit-learn + Streamlit | SMS Spam Detection | MCA Project")