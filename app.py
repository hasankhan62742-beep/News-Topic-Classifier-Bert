"""News Topic Classifier — Streamlit app.

Inference only: a pre-trained BERT model fine-tuned on AG News classifies
a news article into World / Sports / Business / Sci-Tech.
No fine-tuning happens on Streamlit Cloud — the model is loaded from
Hugging Face and cached.
"""
import streamlit as st

st.set_page_config(page_title="News Topic Classifier (BERT)", page_icon="📰")
st.title("📰 News Topic Classifier")
st.caption("BERT fine-tuned on AG News — World, Sports, Business, Sci/Tech.")

MODELS = [
    "mrm8488/bert-tiny-finetuned-ag_news",   # small, fast, Streamlit-Cloud friendly
    "textattack/bert-base-uncased-ag-news",  # full BERT fallback
]
LABELS = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


@st.cache_resource
def load_classifier():
    from transformers import pipeline
    last_error = None
    for name in MODELS:
        try:
            return pipeline("text-classification", model=name, top_k=None), name
        except Exception as e:  # noqa: BLE001 - try the next model
            last_error = e
    raise RuntimeError(f"Could not load any AG News model: {last_error}")


try:
    classifier, model_name = load_classifier()
    st.success(f"Model loaded: `{model_name}`")
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the BERT model: {e}")
    st.info("Check your internet connection and reload the page.")
    st.stop()

examples = {
    "World": "The United Nations Security Council met on Tuesday to discuss the escalating conflict and called for an immediate ceasefire.",
    "Sports": "The striker scored twice in the second half as his team came from behind to win the championship final 3-1.",
    "Business": "Shares rose sharply after the company reported quarterly profits well above analyst expectations, driven by strong cloud revenue.",
    "Sci/Tech": "Researchers announced a new quantum processor that can solve in minutes problems that would take classical supercomputers thousands of years.",
}
choice = st.selectbox("Try an example, or write your own below:", ["— write your own —"] + list(examples))
text = st.text_area("News article text", value=examples.get(choice, ""), height=140)

if st.button("Classify") and text.strip():
    with st.spinner("Classifying with BERT..."):
        results = classifier(text.strip(), truncation=True)[0]
    results = sorted(results, key=lambda r: r["score"], reverse=True)
    top = results[0]
    label = LABELS.get(int(top["label"].split("_")[-1]), top["label"]) \
        if top["label"].startswith("LABEL_") else top["label"]
    st.metric("Predicted topic", label, f"{top['score']:.1%} confidence")
    st.subheader("All categories")
    scores = {}
    for r in results:
        lab = LABELS.get(int(r["label"].split("_")[-1]), r["label"]) \
            if r["label"].startswith("LABEL_") else r["label"]
        scores[lab] = round(r["score"], 4)
    st.bar_chart(scores)
