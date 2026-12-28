import pandas as pd
import re

from faq_rag import config


def normalize(text):
    """Unify Persian letters, fix broken half-spaces and drop 'پاسخ:'."""
    text = str(text).replace("ي", "ی").replace("ك", "ک").replace("پاسخ:", "")
    text = re.sub("[\u200e\u200f]", "", text)  # invisible direction marks
    text = re.sub("[\u00ad\u00ac\u200c]+", "\u200c", text)  # half-spaces
    text = re.sub(" \u200c|\u200c ", " ", text)
    return text.strip()


def load_faq():
    """Return the FAQ; the "id" column is the chunk id."""
    df = pd.read_csv(config.DATA_CSV)
    df["question"] = df["question"].map(normalize)
    df["answer"] = df["answer"].map(normalize)
    return df