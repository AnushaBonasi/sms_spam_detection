import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

def load_data(path):
    df = pd.read_csv(path, encoding='latin-1')[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

def preprocess_text(text):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    text = re.sub('[^a-zA-Z]', ' ', text).lower()
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

def add_features(df):
    df['num_characters'] = df['message'].apply(len)
    df['num_words'] = df['message'].apply(lambda x: len(x.split()))
    df['num_sentences'] = df['message'].apply(lambda x: len(x.split('.')))
    df['clean_text'] = df['message'].apply(preprocess_text)
    return df