"""Four offline reranking policies over the same, already fused candidates.

Inputs retain the original retrieval order. Neither retrieval scores nor labels
participate in the second fusion.
"""

from math import isfinite
from numbers import Real


def dual_score(zh_rank: int, en_rank: int) -> float:
    """Equal reciprocal-rank contributions from two one-based reranker ranks."""
    if any(type(r) is not int or r < 1 for r in (zh_rank, en_rank)):
        raise ValueError("Reranker ranks must be positive integers")
    return 1 / (60 + zh_rank) + 1 / (60 + en_rank)


def orders(
    ids: list[str], languages: list[str], zh: list[float], en: list[float]
) -> dict[str, list[str]]:
    """Rank by one query, within fixed language slots, or by bilingual rank fusion.

    All sorts are stable and start in the input RRF order, including the final
    dual sort. Two equal logits therefore receive consecutive positional ranks.
    """
    if not len(ids) == len(languages) == len(zh) == len(en):
        raise ValueError("Candidate IDs, languages and score lists must align")
    if any(not isinstance(key, str) or not key.strip() for key in ids):
        raise ValueError("Expected nonblank string IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate candidate ID")
    if any(lang not in ("zh", "en") for lang in languages):
        raise ValueError("Candidate language must be zh or en")
    for scores in (zh, en):
        if any(isinstance(s, bool) or not isinstance(s, Real) or not isfinite(s) for s in scores):
            raise ValueError("Expected finite numeric logits")

    positions = range(len(ids))
    zh_order = sorted(positions, key=zh.__getitem__, reverse=True)
    en_order = sorted(positions, key=en.__getitem__, reverse=True)

    # Cross-language logits need not be calibrated. Fill each slot only from
    # the document's own language queue, preserving the original language mix.
    queues = {
        "zh": (i for i in zh_order if languages[i] == "zh"),
        "en": (i for i in en_order if languages[i] == "en"),
    }
    matched = [ids[next(queues[lang])] for lang in languages]

    # Use full rankings (not the language queues) for dual RRF.
    zh_rank = {i: rank for rank, i in enumerate(zh_order, 1)}
    en_rank = {i: rank for rank, i in enumerate(en_order, 1)}
    dual = sorted(positions, key=lambda i: dual_score(zh_rank[i], en_rank[i]), reverse=True)
    return {
        "zh": [ids[i] for i in zh_order],
        "en": [ids[i] for i in en_order],
        "matched": matched,
        "dual": [ids[i] for i in dual],
    }
