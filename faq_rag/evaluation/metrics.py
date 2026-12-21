def hit_at_k(ranked_ids, correct_id, k):
    """1 if the correct chunk is among the first k results, else 0."""
    return int(correct_id in ranked_ids[:k])


def reciprocal_rank(ranked_ids, correct_id):
    """1/rank of the correct chunk, or 0 if it was not retrieved."""
    for position, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id == correct_id:
            return 1 / position
    return 0.0