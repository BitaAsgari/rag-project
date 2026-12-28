from faq_rag.retrieval.hybrid import fuse


def test_fuse_prefers_entries_found_by_both():
    vector = [{"id": "1"}, {"id": "2"}]
    keyword = [{"id": "3"}, {"id": "2"}]
    assert fuse([vector, keyword], k=1) == [{"id": "2"}]