import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from tokenizers import Tokenizer

# Allow importing src/preprocessing.py when running from project root or dashboard/
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.preprocessing import clean_text

CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
MAX_LEN = 35

MODEL_OPTIONS = {
    "LSTM (Final Model)": os.path.join(ROOT_DIR, "models", "final_model.keras"),
    "GRU": os.path.join(ROOT_DIR, "models", "gru_model.keras"),
    "SimpleRNN": os.path.join(ROOT_DIR, "models", "rnn_model.keras"),
}
TOKENIZER_PATH = os.path.join(ROOT_DIR, "models", "wordlevel_tokenizer.json")


@st.cache_resource
def get_tokenizer():
    return Tokenizer.from_file(TOKENIZER_PATH)


@st.cache_resource
def get_model(model_path: str):
    return load_model(model_path)


def encode_and_pad(text: str, tokenizer: Tokenizer, max_len: int = MAX_LEN) -> np.ndarray:
    pad_id = tokenizer.token_to_id("[PAD]")
    ids = tokenizer.encode(text).ids[:max_len]
    ids = ids + [pad_id] * (max_len - len(ids))
    return np.array([ids], dtype=np.int32)


st.set_page_config(page_title="AG News Classifier", page_icon="📰", layout="centered")
st.title("📰 AG News Article Classifier")
st.write("Classify news articles into **World**, **Sports**, **Business**, or **Sci/Tech**.")

selected_name = st.sidebar.selectbox("Select Model", list(MODEL_OPTIONS.keys()))
tokenizer = get_tokenizer()
model = get_model(MODEL_OPTIONS[selected_name])

title = st.text_input("Article Title", placeholder="e.g. Apple unveils new AI chip for MacBooks")
description = st.text_area(
    "Article Description",
    height=140,
    placeholder="e.g. The tech giant announced its latest processor at a developer conference in California.",
)

if st.button("Classify Article", type="primary"):
    raw_text = f"{title} {description}".strip()
    if not raw_text:
        st.warning("Please enter a title or description.")
    else:
        cleaned = clean_text(raw_text)
        seq = encode_and_pad(cleaned, tokenizer, MAX_LEN)
        probs = model.predict(seq, verbose=0)[0]

        pred_idx = int(np.argmax(probs))
        pred_label = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx]) * 100

        st.success(f"Predicted Category: **{pred_label}** ({confidence:.2f}%)")

        with st.expander("See preprocessed text"):
            st.code(cleaned if cleaned else "(empty after cleaning)")

        prob_df = pd.DataFrame(
            {"Category": CLASS_NAMES, "Probability (%)": [round(float(p) * 100, 2) for p in probs]}
        ).set_index("Category")
        st.bar_chart(prob_df)
        st.dataframe(prob_df, use_container_width=True)
