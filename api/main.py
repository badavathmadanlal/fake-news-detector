import re, joblib, numpy as np
from scipy.sparse import hstack, csr_matrix
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="VeriNews AI — Fake News Detection API", version="1.0.0")
art = joblib.load("models/verinews_pipeline.joblib")
model, explainer_clf, vectorizer, thresh = art["model"], art["explainer_clf"], art["vectorizer"], art["threshold"]
vocab = vectorizer.get_feature_names_out()

def extract_stylometry(text):
    length = max(len(text), 1)
    words = text.split()
    w_count = max(len(words), 1)
    caps = sum(1 for c in text if c.isupper()) / length
    excl = text.count("!") / length
    quest = text.count("?") / length
    quotes = (text.count('"') + text.count("'")) / length
    avg_w = sum(len(w) for w in words) / w_count
    return csr_matrix(np.array([[caps, excl, quest, quotes, avg_w, np.log1p(w_count)]], dtype=np.float32))

def clean_text(text):
    text = re.sub(r"http\S+|www\S+", "", str(text).lower())
    text = re.sub(r"[^a-z0-9\s!?']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

class ArticleRequest(BaseModel):
    title: str = Field(default="", example="BREAKING: Secret cure doctors don't want you to know!!!")
    text: str = Field(..., min_length=10, example="Share this before they delete it! Miracle herb cures everything overnight without clinical trials.")

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/analyze")
def analyze_article(req: ArticleRequest):
    try:
        full_raw = f"{req.title} {req.text}".strip()
        cleaned = clean_text(full_raw)
        tfidf_vec = vectorizer.transform([cleaned])
        style_vec = extract_stylometry(full_raw)
        X = hstack([tfidf_vec, style_vec])

        fake_prob = float(model.predict_proba(X)[0][1])
        verdict = "HIGH RISK - LIKELY FAKE" if fake_prob >= 0.70 else ("UNCERTAIN - VERIFY SOURCES" if fake_prob >= 0.40 else "CREDIBLE - LIKELY REAL")

        # Token-level contribution attribution
        coefs = explainer_clf.coef_[0][:len(vocab)]
        nz_indices = tfidf_vec.nonzero()[1]
        drivers = sorted(
            [(vocab[i], float(tfidf_vec[0, i] * coefs[i])) for i in nz_indices],
            key=lambda x: abs(x[1]),
            reverse=True
        )[:8]

        return {
            "is_fake": fake_prob >= thresh,
            "fake_probability": round(fake_prob, 4),
            "credibility_score": round((1.0 - fake_prob) * 100, 2),
            "verdict": verdict,
            "top_linguistic_signals": [{"phrase": p, "impact": round(val, 4)} for p, val in drivers]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
