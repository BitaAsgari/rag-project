from faq_rag.evaluation.metrics import hit_at_k, reciprocal_rank


def test_hit_at_k():
    assert hit_at_k(["3", "7", "1"], "7", 1) == 0
    assert hit_at_k(["3", "7", "1"], "7", 2) == 1


def test_reciprocal_rank():
    assert reciprocal_rank(["3", "7", "1"], "7") == 0.5
    assert reciprocal_rank(["3", "7", "1"], "9") == 0.0