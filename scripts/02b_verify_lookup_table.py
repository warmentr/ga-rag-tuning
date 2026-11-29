"""Step 2b: spot-check the lookup table against a direct, independent pipeline run.

Scores a seeded sample of configs (always including the best-tuning configs)
without the grid's reuse tricks and compares to results/lookup_table.
Exits non-zero if any mean differs by more than --tol.

  .venv/Scripts/python scripts/02b_verify_lookup_table.py                  # fresh embeddings
  .venv/Scripts/python scripts/02b_verify_lookup_table.py --cached-embeddings
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragtune.space import Config, SearchSpace  # noqa: E402
from ragtune.verify import sample_configs, verify  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="results/lookup_table")
    ap.add_argument("--chunkings", type=int, default=4, help="number of chunkings to sample")
    ap.add_argument("--per-chunking", type=int, default=8, help="configs per chunking")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.005, help="max allowed |mean nDCG difference|")
    ap.add_argument("--cached-embeddings", action="store_true", help="use cached embeddings (logic-only check)")
    args = ap.parse_args()

    space = SearchSpace.from_yaml(ROOT / "config" / "search_space.yaml")
    with (ROOT / args.table / "lookup_table.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    best = max(float(r["tuning_ndcg"]) for r in rows)
    by_key = {c.key: c for c in space.valid_configs()}
    always = [by_key[r["key"]] for r in rows if float(r["tuning_ndcg"]) == best]

    configs = sample_configs(space, args.chunkings, args.per_chunking, args.seed, always)
    results = verify(ROOT, ROOT / args.table, configs, fresh_embeddings=not args.cached_embeddings,
                     log=lambda m: print(m, flush=True))

    print(f"\n{'config':28s} {'set':6s} {'table':>7s} {'direct':>7s} {'|diff|':>8s} {'exact/q':>8s}")
    for r in results:
        print(f"{r['key']:28s} {r['set']:6s} {r['table_mean']:7.4f} {r['direct_mean']:7.4f} "
              f"{r['abs_diff']:8.5f} {r['exact_match_rate']:8.1%}")
    worst = max(r["abs_diff"] for r in results)
    exact = sum(r["exact_match_rate"] for r in results) / len(results)
    mode = "cached" if args.cached_embeddings else "fresh"
    print(f"\n{len(configs)} configs x 2 sets, {mode} embeddings: max |diff| = {worst:.5f}, "
          f"mean per-question exact match = {exact:.2%}")
    if worst > args.tol:
        print(f"FAIL: max |diff| exceeds tolerance {args.tol}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
