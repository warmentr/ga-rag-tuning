"""Spot-check the lookup table against a direct, independent pipeline run.

The grid reuses work heavily (depth-50 rankings sliced to top_k, one rerank
score per (question, chunk) in the bm25 ∪ dense union, cached embeddings).
This module scores sampled configs the slow, direct way to catch bugs in that
reuse:
- each config retrieves exactly its own top_k from full score matrices
  (no Rankings / first_stage / candidate_union),
- hybrid RRF is re-implemented here,
- rerank scores are computed fresh for exactly that config's first-stage
  pairs (no score cache, no length sorting),
- embeddings are fresh by default (`fresh_embeddings=False` uses the cache).

Fresh GPU computations differ from the cached ones by ~1e-7, which can flip
exact near-ties, so the comparison reports the per-question exact-match rate
and the max |difference| in mean nDCG rather than demanding bit equality.
Shared, separately unit-tested pieces: chunking, BM25 scoring, nDCG.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import yaml

from .data import load_corpus, load_questions
from .metrics import score_question
from .pipeline.chunking import chunk_corpus, load_tokenizer
from .pipeline.indexing import BM25Index, Embedder, embedding_cache_path, load_or_build_embeddings
from .pipeline.rerank import Reranker
from .space import Config, SearchSpace

QUESTION_SETS = ("tuning", "test")


def _top(scores_row: np.ndarray, k: int) -> list[int]:
    return np.argsort(-scores_row, kind="stable")[:k].tolist()


def _rrf(a: list[int], b: list[int], k: int, rrf_k: int) -> list[int]:
    fused: dict[int, float] = {}
    for lst in (a, b):
        for r, c in enumerate(lst):
            fused[c] = fused.get(c, 0.0) + 1.0 / (rrf_k + r + 1)
    return sorted(fused, key=lambda c: (-fused[c], c))[:k]


def direct_scores(
    config: Config,
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    questions: Sequence[str],
    chunk_texts: Sequence[str],
    chunk_aids: np.ndarray,
    labels: Sequence[Sequence[str]],
    reranker: Reranker | None,
    k: int,
    rrf_k: int,
) -> list[float]:
    out = []
    for i, (q, rel) in enumerate(zip(questions, labels)):
        d, b = _top(dense_scores[i], config.top_k), _top(bm25_scores[i], config.top_k)
        lst = {"dense": d, "bm25": b}.get(config.retrieval_type) or _rrf(b, d, config.top_k, rrf_k)
        if config.reranker:
            s = reranker.model.predict([(q, chunk_texts[c]) for c in lst],
                                       batch_size=reranker.batch_size, show_progress_bar=False)
            lst = [lst[j] for j in np.argsort(-np.asarray(s), kind="stable")]
        out.append(score_question(chunk_aids[lst], rel, k))
    return out


def sample_configs(space: SearchSpace, n_chunkings: int, per_chunking: int, seed: int,
                   always: Sequence[Config] = ()) -> list[Config]:
    """Seeded sample: chunkings of `always` plus random ones; per chunking, every
    (retrieval_type, reranker) pair once at a random top_k, plus random extras."""
    rng = np.random.default_rng(seed)
    all_ch = list(space.chunkings())
    chosen = list(dict.fromkeys(c.chunking for c in always))
    rest = [ch for ch in all_ch if ch not in chosen]
    chosen += [rest[i] for i in rng.permutation(len(rest))[: max(0, n_chunkings - len(chosen))]]
    picked = list(always)
    for ch in chosen:
        pool = [c for c in space.valid_configs() if c.chunking == ch and c not in picked]
        by_pair: dict[tuple, list[Config]] = {}
        for c in pool:
            by_pair.setdefault((c.retrieval_type, c.reranker), []).append(c)
        for cands in by_pair.values():
            picked.append(cands[rng.integers(len(cands))])
        extra = [c for c in pool if c not in picked]
        n_extra = max(0, per_chunking - len(by_pair))
        picked += [extra[i] for i in rng.permutation(len(extra))[:n_extra]]
    return sorted(set(picked))


def verify(
    root: Path,
    table_dir: Path,
    configs: Sequence[Config],
    fresh_embeddings: bool = True,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Score `configs` directly and compare to per_question.npz. Returns one row per (config, set)."""
    root = Path(root)
    cfg = yaml.safe_load((root / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    p, paths = cfg["pipeline"], cfg["paths"]
    raw_dir, cache_dir = root / paths["raw_dir"], root / paths["cache_dir"]
    k, rrf_k = cfg["fitness"]["k"], p["rrf_k"]
    bm25_params = {key: v for key, v in p["bm25"].items() if key != "library"}

    table = np.load(Path(table_dir) / "per_question.npz")
    row_of = {key: i for i, key in enumerate(table["keys"].tolist())}

    corpus = load_corpus(raw_dir)
    qsets = {s: load_questions(raw_dir, root / paths["splits"], s) for s in QUESTION_SETS}
    for s in QUESTION_SETS:
        if [q["id"] for q in qsets[s]] != table[f"{s}_qids"].tolist():
            raise RuntimeError(f"{s} question IDs differ from the lookup table's")
    tok = load_tokenizer(p["embedding_model"])
    emb = Embedder(p["embedding_model"], p["embedding_query_prefix"], p["embedding_dtype"], p["embedding_batch_size"])
    rr = Reranker(p["reranker_model"], p["reranker_dtype"], p["reranker_batch_size"],
                  max_length=p["reranker_max_length"])

    rows = []
    by_chunking: dict[tuple[int, int], list[Config]] = {}
    for c in configs:
        by_chunking.setdefault(c.chunking, []).append(c)
    for (size, ov), cs in by_chunking.items():
        log(f"cs{size}_ov{ov}: {len(cs)} configs ...")
        chunks = chunk_corpus(corpus["id"], corpus["contents"], tok, size, ov)
        texts = [c.text for c in chunks]
        aids = np.array([c.article_id for c in chunks])
        if fresh_embeddings:
            E = emb.embed_passages(texts, show_progress=False)
        else:
            E = load_or_build_embeddings(chunks, lambda x: emb.embed_passages(x, show_progress=False),
                                         emb.settings, embedding_cache_path(cache_dir, p["embedding_model"], size, ov))
        bm25 = BM25Index(texts, **bm25_params)
        for s in QUESTION_SETS:
            qs = [q["question"] for q in qsets[s]]
            labels = [q["article_ids"] for q in qsets[s]]
            dense_scores = emb.embed_queries(qs) @ E.T
            bm25_scores = bm25.scores(qs)
            for c in cs:
                got = np.array(direct_scores(c, dense_scores, bm25_scores, qs, texts, aids, labels, rr, k, rrf_k))
                want = table[s][row_of[c.key]]
                rows.append({
                    "key": c.key, "set": s,
                    "table_mean": float(want.mean()), "direct_mean": float(got.mean()),
                    "abs_diff": float(abs(got.mean() - want.mean())),
                    "exact_match_rate": float(np.mean(np.isclose(got, want, rtol=0, atol=1e-12))),
                })
    return rows
