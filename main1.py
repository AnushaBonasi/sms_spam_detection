import pandas as pd
import re
import nltk
import joblib
import os
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# ── 1. Load Dataset ──────────────────────────────────────────
print("Loading dataset...")

url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

try:
    df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
    print(f"Loaded from internet: {df.shape[0]} messages")
except:
    # fallback to local file
    df = pd.read_csv('data/spam.csv')
    print(f"Loaded from local file: {df.shape[0]} messages")

df['label'] = df['label'].map({'ham': 0, 'spam': 1})
print(f"Spam: {df['label'].sum()} | Ham: {len(df) - df['label'].sum()}")

# ── 2. Preprocess Text ───────────────────────────────────────
print("\nPreprocessing text...")

def preprocess(text):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    text = re.sub('[^a-zA-Z]', ' ', str(text)).lower()
    words = [ps.stem(w) for w in text.split() if w not in stop_words]
    return ' '.join(words)

df['clean_text'] = df['message'].apply(preprocess)
print("Preprocessing done.")

# ── 3. Train/Test Split ──────────────────────────────────────
X = df['clean_text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

# ── 4. Build & Train Model ───────────────────────────────────
print("\nTraining SVM model...")

model = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=3000)),
    ('clf', SVC(kernel='linear', probability=True))
])

model.fit(X_train, y_train)
print("Training complete!")

# ── 5. Evaluate ──────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n{'='*40}")
print(f"  Accuracy : {acc*100:.2f}%")
print(f"{'='*40}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# ── 6. Save Model ────────────────────────────────────────────
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/best_model.pkl')
print("\nModel saved to models/best_model.pkl")
print("\nDone! Now run: streamlit run app.py")