import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

model = joblib.load('models/best_model.pkl')

def preprocess(text):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    text = re.sub('[^a-zA-Z]', ' ', text).lower()
    words = [ps.stem(w) for w in text.split() if w not in stop_words]
    return ' '.join(words)

st.set_page_config(page_title="SMS Spam Detector", page_icon="📱")
st.title("📱 SMS Spam Detection System")
st.subheader("Enter an SMS message below:")

user_input = st.text_area("Message", height=150)

if st.button("Predict"):
    cleaned = preprocess(user_input)
    prediction = model.predict([cleaned])[0]
    prob = model.predict_proba([cleaned])[0][1]

    if prediction == 1:
        st.error(f"🚨 SPAM detected! (Confidence: {prob:.2%})")
    else:
        st.success(f"✅ This is HAM (not spam). (Confidence: {1-prob:.2%})")