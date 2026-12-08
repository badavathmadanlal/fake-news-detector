<div align="center">

# 📰 VeriNews AI — Real-Time Misinformation & Fake News Detector

*An end-to-end NLP credibility engine combining TF-IDF n-gram modeling, stylometric feature engineering, calibrated probability scoring, and token-level explainability.*

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/NLP-TF--IDF%20%2B%20Stylometry-8A2BE2?style=for-the-badge" alt="NLP" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Render-46E3B7?style=for-the-badge&logo=render&logoColor=black" alt="Render" />
</p>

<p align="center">
  <a href="https://fake-news-detector-6e61.onrender.com"><b>🌐 Live App</b></a> •
  <a href="https://github.com/badavathmadanlal/fake-news-detector"><b>💻 GitHub Repo</b></a> •
  <a href="https://www.linkedin.com/in/badavathmadanlal/"><b>👨‍💻 Author</b></a>
</p>

</div>

---

## 🚀 Overview

**VeriNews AI** is a full-stack Natural Language Processing (NLP) classification and risk-auditing application engineered to evaluate the linguistic credibility of news headlines and articles in real time. Rather than relying solely on keyword matching, the pipeline fuses **unigram/bigram TF-IDF representations** with **6 quantitative stylometric signals** (capitalization ratio, exclamation/question density, quotation frequency, average word length, and log word count) inside a **Sigmoid-Calibrated Logistic Regression** model.

> ⚠️ **Note:** This project is trained on the benchmark `fake_or_real_news` dataset (6,335 labeled articles) for academic and portfolio demonstration and should be used as an analytical aid alongside primary source verification.

---

## 🎯 Project Objectives

| 📌 Objective | Description |
|:---|:---|
| **Hybrid NLP Feature Fusion** | Combine semantic TF-IDF n-grams with structural stylometry to capture both topical cues and sensationalist writing style. |
| **Calibrated Probability Output** | Apply `CalibratedClassifierCV` (sigmoid calibration) so predicted probabilities accurately reflect empirical confidence. |
| **Token-Level Explainability** | Surface the exact words and bigrams pushing an article toward *Fake* or *Credible* via linear coefficient attribution. |
| **Actionable Credibility Tiering** | Map raw probabilities into clear triage verdicts (`CREDIBLE`, `UNCERTAIN - VERIFY SOURCES`, `HIGH RISK - LIKELY FAKE`). |
| **Low-Latency REST Inference** | Expose a validated FastAPI `/analyze` microservice with interactive OpenAPI documentation. |
| **Interactive Auditing UI** | Provide a Streamlit interface for single-article evaluation and bulk CSV headline auditing. |

---

## ✨ Key Features

| Module | Description |
|:---|:---|
| 🔍 **Live Article Credibility Check** | Real-time scoring of custom or preset headlines and article bodies with instant credibility score (`0–100`). |
| 🧠 **N-Gram Attribution Chart** | Interactive horizontal Plotly bar chart highlighting the top 8 influential phrases per article. |
| ✍️ **Stylometric Signal Extraction** | Measures uppercase shouting, excessive punctuation (`!`, `?`), quote density, and lexical length. |
| 📂 **Batch Headline CSV Audit** | Upload multi-row CSV files to score up to 50 articles in one pass and export audit verdicts. |
| 🛡️ **Validated FastAPI Backend** | Pydantic input validation enforcing minimum text length and structured JSON responses. |

---

## 📈 Model Performance & Evaluation

Evaluated on a stratified 20% holdout test split (**1,267 articles**) from the 6,335-article corpus:

<div align="center">

| Metric | Score | Significance |
|:---|:---|:---|
| **ROC-AUC** | `0.9863` | Near-optimal discrimination between credible and fabricated articles |
| **F1-Score (Fake Class)** | `0.9472` | Balanced precision (`94.50%`) and recall (`94.94%`) on misinformation |
| **Overall Accuracy** | `94.71%` | Consistent generalization across unseen test headlines and bodies |

</div>

---

## 🧭 Workflows

### ⚡ Real-Time Article Inference & Attribution Workflow
```text
 Headline + Article Body Input
               ↓
   Regex Cleaning & Normalization
               ↓
   ┌───────────┴───────────┐
   ▼                       ▼
TF-IDF Vectorizer    Stylometry Extractor
(15,000 N-Grams)     (6 Structural Ratios)
   └───────────┬───────────┘
               ▼
   Sparse Feature Matrix Concatenation
               ↓
 CalibratedClassifierCV Inference (0.0 – 1.0)
               ↓
   Token Weight Attribution (Top 8 N-Grams)
               ↓
  JSON Verdict → Streamlit UI & Plotly Chart
```

### 🧪 NLP Training & Serialization Workflow
```text
 Raw News Corpus (data/news.csv — 6,335 rows)
                      ↓
       Stratified 80/20 Train-Test Split
                      ↓
   Fit TF-IDF (1,2-grams) + Extract Stylometry
                      ↓
  Train Calibrated LogisticRegression (cv=3)
                      ↓
  Fit Interpretable Explainer Weights on Train
                      ↓
 Serialize Pipeline (verinews_pipeline.joblib)
```

---

## 🛠️ Technology Stack

| Category | Technologies |
|:---|:---|
| **NLP & Machine Learning** | Python, Scikit-Learn, TF-IDF Vectorizer, CalibratedClassifierCV, SciPy Sparse |
| **Explainable AI (XAI)** | Token-Level Linear Feature Attribution |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend & Visualization** | Streamlit, Plotly, Pandas, NumPy |
| **Deployment & DevOps** | Render, Git, GitHub, Bash |

---

## 🏗️ System Architecture

```text
┌──────────────────────────────────────────┐
│           Streamlit Frontend             │
│  Live Credibility Check / Batch CSV Audit│
└────────────────────┬─────────────────────┘
                     │ (REST / JSON)
                     ▼
┌──────────────────────────────────────────┐
│              FastAPI Server              │
│   /health  •  /analyze  •  /docs (OpenAPI)│
└────────────────────┬─────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────┐
│        Serialized Inference Pipeline     │
│ TF-IDF + Stylometry → Calibrated Model   │
└────────────────────┬─────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────┐
│      models/verinews_pipeline.joblib     │
│  Calibrated Model • Explainer • Vocab    │
└──────────────────────────────────────────┘
```

---

## 📂 Project Structure

```text
fake-news-detector/
│
├── api/
│   ├── __init__.py
│   └── main.py                   # FastAPI inference & token attribution API
│
├── frontend/
│   └── app.py                    # Streamlit credibility dashboard & Plotly UI
│
├── src/
│   ├── __init__.py
│   └── train.py                  # Text cleaning, stylometry, TF-IDF & training
│
├── models/
│   └── verinews_pipeline.joblib  # Serialized calibrated model & vectorizer
│
├── data/
│   └── news.csv                  # Local training corpus (gitignored)
│
├── start.sh                      # Dual-process startup script for Render
├── requirements.txt              # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## 📋 Project Information

| Property | Details |
|:---|:---|
| **Project Name** | VeriNews AI — Real-Time Misinformation & Fake News Detector |
| **Type** | End-to-End NLP & Applied AI Engineering Project |
| **Domain** | Natural Language Processing / Media Integrity / Explainable AI |
| **ML Core** | TF-IDF N-Grams + Stylometry + Calibrated Logistic Regression |
| **Backend** | FastAPI + Uvicorn |
| **Frontend** | Streamlit + Plotly |
| **Deployment** | Render Cloud (`fake-news-detector-6e61.onrender.com`) |

---

## ⚙️ Installation & Local Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/badavathmadanlal/fake-news-detector.git](https://github.com/badavathmadanlal/fake-news-detector.git)
cd fake-news-detector
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/Scripts/activate   # On Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

### 3. Train the NLP Pipeline *(Optional — Pre-trained artifact included)*
```bash
python src/train.py
```

### 4. Launch the FastAPI Backend
```bash
uvicorn api.main:app --reload --port 8000
```

### 5. Launch the Streamlit Dashboard
Open a second terminal window in the project root:
```bash
source venv/Scripts/activate
streamlit run frontend/app.py
```

---

## 🔌 API Overview

| Method | Endpoint | Description |
|:---|:---|:---|
| `GET` | `/health` | Verifies API uptime and confirms the serialized NLP pipeline is loaded |
| `POST` | `/analyze` | Accepts `title` and `text` and returns `fake_probability`, `credibility_score`, `verdict`, and `top_linguistic_signals` |
| `GET` | `/docs` | Interactive Swagger UI for testing payloads directly in the browser |

---

## ⚠️ Limitations

- **Corpus Era & Domain Bias:** Trained on historical political and general news articles; rapidly evolving slang or breaking niche events may trigger `UNCERTAIN` scores.
- **Surface Linguistic Cues:** Analyzes writing style and n-gram patterns rather than querying live external fact-checking knowledge graphs.
- **Free-Tier Cold Starts:** Hosted on Render's free instance, which spins down after 15 minutes of inactivity (~45s initial wake-up latency).

---

## 🔮 Future Scope

- **RAG Fact-Checking Integration:** Cross-reference extracted claims against live Wikipedia or verified news APIs using Retrieval-Augmented Generation.
- **Transformer Fine-Tuning:** Distil or quantize a compact DeBERTa/DistilBERT encoder for deeper semantic context modeling.
- **URL Article Scraper:** Allow users to paste a live news URL to automatically extract and audit headline and body text.
- **Multilingual Misinformation Detection:** Extend preprocessing and embeddings to support regional Indian languages alongside English.

---

## 👨‍💻 Author

**Badavath Madanlal**

🎓 **B.Tech — Computer Science & Engineering**  
🏫 **National Institute of Technology, Silchar**  

[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/badavathmadanlal)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/badavathmadanlal/)

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
