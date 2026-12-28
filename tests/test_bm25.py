from faq_rag.retrieval.bm25 import tokenize


def test_tokenize_splits_half_spaces():
    assert tokenize("دانش\u200cبنیان؟") == ["دانش", "بنیان"]