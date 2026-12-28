from faq_rag.data import normalize


def test_normalize_letters_and_prefix():
    assert normalize("پاسخ: علي و كتاب") == "علی و کتاب"


def test_normalize_half_spaces():
    assert normalize("می\u00adتواند") == "می\u200cتواند"
    assert normalize("صندوق\u00acهای") == "صندوق\u200cهای"