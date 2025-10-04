
import re
import joblib
import streamlit as st

@st.cache_resource
def load_model():
    return joblib.load("sentiment_pipeline.pkl")

pipe = load_model()

def quick_clean(text: str) -> str:
    # Lightweight cleaning (no heavy NLTK deps)
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)                         # HTML
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)    # URLs
    text = re.sub(r"[^a-zA-Z0-9' ]", " ", text)                # symbols
    text = re.sub(r"\s+", " ", text).strip()
    return text

st.set_page_config(page_title="IMDb Sentiment", page_icon="🎬", layout="centered")

st.title("🎬 IMDb Sentiment Analyzer")
st.caption("TF-IDF + Logistic Regression • Trained on IMDb reviews")

with st.sidebar:
    st.header("About")
    st.markdown(
        "- **Model**: TF-IDF (uni+bi) + Logistic Regression\n"
        "- **Metrics**: Accuracy ≈ 0.89, ROC-AUC ≈ 0.96\n"
        "- **Note**: Demo app; not audited for bias or safety."
    )
    st.divider()
    st.subheader("Try an example")
    ex_pos = """This movie was amazing! The performances were outstanding and the story kept me hooked."""
    ex_neg = """Terribly boring. The plot dragged on and I couldn't wait for it to end."""
    if st.button("Load Positive Example"):
        st.session_state['sample'] = ex_pos
    if st.button("Load Negative Example"):
        st.session_state['sample'] = ex_neg

sample = st.text_area(
    "Enter a review",
    key="sample",
    height=180,
    placeholder="e.g., The movie was surprisingly good—tight screenplay and great performances!"
)

col1, col2 = st.columns([1,1])
with col1:
    run = st.button("Analyze")

if run:
    if not sample or not sample.strip():
        st.warning("Please enter a review text.")
    else:
        txt = quick_clean(sample)
        proba = pipe.predict_proba([txt])[0, 1]
        pred_label = "Positive 😊" if proba >= 0.5 else "Negative 😞"
        st.subheader(f"Prediction: {pred_label}")
        st.caption(f"Confidence (P(positive)): **{proba:.3f}**")

        # Simple local explanation: show influential phrases (best-effort)
        try:
            vec = pipe.named_steps["tfidf"]
            lr  = pipe.named_steps["lr"]
            Xrow = vec.transform([txt])
            contrib = (Xrow.multiply(lr.coef_[0])).toarray().ravel()
            nz = contrib.nonzero()[0]
            feats = vec.get_feature_names_out()[nz]
            vals  = contrib[nz]
            import numpy as np
            top_pos_idx = np.argsort(vals)[-8:][::-1]
            top_neg_idx = np.argsort(vals)[:8]

            st.write("**Top phrases pushing → positive**")
            st.write(", ".join([feats[i] for i in top_pos_idx]))
            st.write("**Top phrases pushing → negative**")
            st.write(", ".join([feats[i] for i in top_neg_idx]))
        except Exception:
            pass
