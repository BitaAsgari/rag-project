import pandas as pd

from faq_rag import config


def normalize(text):
    """Unify Arabic/Persian letters and drop the 'پاسخ:' prefix."""
    return (
        str(text).replace("ي", "ی").replace("ك", "ک").replace("پاسخ:", "").strip()
    )


def load_faq():
    """Return the FAQ as a DataFrame; the row index is the chunk id."""
    df = pd.read_csv(config.DATA_CSV)
    df["question"] = df["question"].map(normalize)
    df["answer"] = df["answer"].map(normalize)
    return df