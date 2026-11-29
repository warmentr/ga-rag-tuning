"""Step 3: run every (method, budget, seed) against the lookup table.

2 methods x budgets (config/experiment.yaml) x seeds first..last.
Writes:
  results/runs/<method>/b<budget>/seed_<seed>.json   full record incl. trajectory
  results/tables/runs_summary.csv                    one row per run (no trajectory)
  results/runs/manifest.json                         git commit, config hashes, table identity
Runs are deterministic, so re-running overwrites with identical results.
Refuses to run if config/ga_params.yaml has uncommitted changes.

  .venv/Scripts/python scripts/03_run_experiments.py
"""

import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragtune.lookup import LookupTable  # noqa: E402
from ragtune.runner import METHODS, run_one  # noqa: E402
from ragtune.search.ga import GAParams  # noqa: E402
from ragtune.space import SearchSpace  # noqa: E402

SUMMARY_FIELDS = [
    "method", "budget_fraction", "budget", "seed", "best_key", "best_tuning", "best_test",
    "gap", "rank", "hit_optimum", "evals_to_best", "n_unique", "n_calls", "n_revisits",
    "stopped_by", "generations",
]  # no timing column, so the committed CSV is byte-for-byte reproducible


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main() -> None:
    cfg_path = ROOT / "config" / "experiment.yaml"
    ga_path = ROOT / "config" / "ga_params.yaml"
    table_dir = ROOT / "results" / "lookup_table"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    tree_clean_at_start = not git("status", "--porcelain")
    if git("status", "--porcelain", "--", "config/ga_params.yaml"):
        sys.exit("config/ga_params.yaml has uncommitted changes; GA settings must be committed first.")

    space = SearchSpace.from_yaml(ROOT / "config" / "search_space.yaml")
    table = LookupTable.from_csv(table_dir / "lookup_table.csv", space)
    ga_params = GAParams.from_yaml(ga_path)
    seeds = range(cfg["seeds"]["first"], cfg["seeds"]["last"] + 1)
    budgets = cfg["budgets"]

    runs_dir = ROOT / "results" / "runs"
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.perf_counter()
    for method in METHODS:
        for frac in budgets:
            for seed in seeds:
                rec = run_one(method, frac, seed, space, table, ga_params)
                out = runs_dir / method / f"b{rec['budget']}" / f"seed_{seed:03d}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(rec) + "\n", encoding="utf-8")
                rows.append({f: rec[f] for f in SUMMARY_FIELDS})
            print(f"{method:6s} budget {space.budget(frac):3d}: {len(seeds)} runs done", flush=True)

    with (tables_dir / "runs_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(rows)

    table_meta = json.loads((table_dir / "metadata.json").read_text(encoding="utf-8"))
    manifest = {
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "working_tree_clean_at_start": tree_clean_at_start,
        "ga_params_last_commit": git("log", "-1", "--format=%H %cI", "--", "config/ga_params.yaml"),
        "ga_params_sha256": sha256(ga_path),
        "experiment_yaml_sha256": sha256(cfg_path),
        "lookup_table_csv_sha256": sha256(table_dir / "lookup_table.csv"),
        "lookup_table_run_key": table_meta["run_key"],
        "methods": list(METHODS),
        "budgets": {str(fr): space.budget(fr) for fr in budgets},
        "seeds": [seeds[0], seeds[-1]],
        "n_runs": len(rows),
        "seconds": time.perf_counter() - t0,
    }
    (runs_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    call_limited = sum(r["stopped_by"] == "call_limit" for r in rows)
    print(f"{len(rows)} runs in {manifest['seconds']:.1f}s; call-limited runs: {call_limited}")
    print(f"Wrote {runs_dir.relative_to(ROOT)}/ and {(tables_dir / 'runs_summary.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
