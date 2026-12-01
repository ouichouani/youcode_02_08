import html
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def _ensure_nltk_data():
    """Download required NLTK corpora if not already present (useful in Docker)."""
    for resource in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


_ensure_nltk_data()
_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str, remove_stopwords: bool = True, lemmatize: bool = False) -> str:
    """Normalize and clean a news article string for training and inference."""
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not remove_stopwords and not lemmatize:
        return text

    words = text.split()
    if remove_stopwords:
        words = [w for w in words if w not in _STOP_WORDS]
    if lemmatize:
        words = [_LEMMATIZER.lemmatize(w) for w in words]

    return " ".join(words)
