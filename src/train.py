import os, re, joblib, numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, roc_auc_score, f1_score

def extract_stylometry(texts):
    feats = []
    for t in texts:
        t = str(t)
        length = max(len(t), 1)
        words = t.split()
        w_count = max(len(words), 1)
        caps = sum(1 for c in t if c.isupper()) / length
        excl = t.count("!") / length
        quest = t.count("?") / length
        quotes = (t.count('"') + t.count("'")) / length
        avg_w = sum(len(w) for w in words) / w_count
        feats.append([caps, excl, quest, quotes, avg_w, np.log1p(w_count)])
    return csr_matrix(np.array(feats, dtype=np.float32))

def clean_text(text):
    text = re.sub(r"http\S+|www\S+", "", str(text).lower())
    text = re.sub(r"[^a-z0-9\s!?']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def train_model():
    print("Loading dataset from data/news.csv...")
    df = pd.read_csv("data/news.csv").dropna(subset=["text", "label"])
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df, df["label"].astype(int), test_size=0.2, random_state=42, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    X_tr_tfidf = vectorizer.fit_transform(X_train["clean_text"])
    X_te_tfidf = vectorizer.transform(X_test["clean_text"])

    X_tr_style = extract_stylometry(X_train["text"])
    X_te_style = extract_stylometry(X_test["text"])

    X_tr = hstack([X_tr_tfidf, X_tr_style])
    X_te = hstack([X_te_tfidf, X_te_style])

    print("Training Calibrated TF-IDF + Stylometry Classifier...")
    base_clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)
    model = CalibratedClassifierCV(base_clf, cv=3, method="sigmoid")
    model.fit(X_tr, y_train)

    probs = model.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f} | F1-Score: {f1_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, digits=4))

    # Fit standalone LogisticRegression on full train for interpretable token weights
    explainer_clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump({
        "model": model,
        "explainer_clf": explainer_clf,
        "vectorizer": vectorizer,
        "threshold": 0.5
    }, "models/verinews_pipeline.joblib")
    print("Model saved to models/verinews_pipeline.joblib")

if __name__ == "__main__":
    train_model()
