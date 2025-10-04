
# 🎬 IMDb Sentiment Analyzer — Streamlit App

A lightweight Streamlit web app for classifying IMDb reviews as **positive** or **negative** using a saved
scikit-learn pipeline: **TF-IDF (unigrams + bigrams) + Logistic Regression**.

## 🚀 Quickstart (local)
```bash
# create & activate a venv (optional but recommended)
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# place your trained model here as: sentiment_pipeline.pkl
streamlit run app.py
```

## 📦 Files
- `app.py` — Streamlit UI (loads the saved pipeline and predicts sentiment)
- `sentiment_pipeline.pkl` — **your saved pipeline** (TfidfVectorizer + LogisticRegression)
- `requirements.txt` — minimal dependencies
- `.streamlit/config.toml` — theme configuration

## 🌐 Deploy on Streamlit Community Cloud
1. Push this folder to a **public GitHub repo**.
2. Go to https://streamlit.io/cloud → **New app** → select your repo/branch.
3. Main file path: `app.py`
4. Deploy. The first build may take a couple of minutes.

## 📈 Model (example metrics from training)
- Accuracy: ~0.89
- ROC-AUC: ~0.96

> Tip: The model expects lightly cleaned English text; the app performs a quick regex clean.

## ⚠️ Notes
- This is a demo; not audited for bias, fairness, or safety.
- Do not upload or process sensitive data.
