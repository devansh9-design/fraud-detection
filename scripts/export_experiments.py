"""Export every MLflow run to reports/experiments.md (params, metrics, git commit)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

from fraud.config import REPORTS_DIR, mlflow_uri  # noqa: E402
from fraud.tracking import EXPERIMENT  # noqa: E402

METRICS = ["pr_auc", "roc_auc", "recall_at_p90", "recall_at_p95", "precision_at_k", "brier"]


def fmt(v) -> str:
    if v is None or v != v:
        return ""
    return f"{v:,.4f}" if abs(v) < 100 else f"{v:,.2f}"


def main() -> None:
    mlflow.set_tracking_uri(mlflow_uri())
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["start_time ASC"])
    runs = runs[runs["status"] == "FINISHED"]
    lines = [
        "# Experiment log",
        "",
        "Exported from the local MLflow store by `scripts/export_experiments.py`. Each row is",
        "one logged run; `commit` is the git commit the run was made from. Re-runs are kept,",
        "so the history (including superseded runs) stays visible.",
        "",
    ]
    for stage, title in [("validation", "Model comparison (validation window)"),
                         ("selection", "Calibrated model and threshold (validation window)"),
                         ("leakage", "Leakage experiment (train + validation only)"),
                         ("test", "Final test evaluation (run once)")]:
        sub = runs[runs.get("tags.stage") == stage]
        if sub.empty:
            continue
        lines += [f"## {title}", ""]
        if stage in ("validation", "selection", "test"):
            prefix = "test_" if stage == "test" else "valid_"
            cols = [f"metrics.{prefix}{m}" for m in METRICS]
            head = "| run | date (UTC) | commit | " + " | ".join(METRICS) + " |"
            lines += [head, "|" + "---|" * (3 + len(METRICS))]
            for _, r in sub.iterrows():
                vals = " | ".join(fmt(r.get(c)) for c in cols)
                lines.append(f"| {r['tags.mlflow.runName']} | {r['start_time']:%Y-%m-%d %H:%M} | "
                             f"`{str(r.get('tags.git_commit', ''))[:7]}` | {vals} |")
        else:
            mcols = sorted(c for c in sub.columns if c.startswith("metrics.") and "pr_auc" in c)
            for _, r in sub.iterrows():
                lines.append(f"- run `{r['run_id'][:8]}` ({r['start_time']:%Y-%m-%d %H:%M}, "
                             f"commit `{str(r.get('tags.git_commit', ''))[:7]}`)")
                for c in mcols:
                    lines.append(f"  - {c.removeprefix('metrics.')}: {fmt(r[c])}")
        lines.append("")
        pcols = [c for c in sub.columns if c.startswith("params.") and sub[c].notna().any()]
        if pcols:
            lines += ["<details><summary>Parameters</summary>", ""]
            for _, r in sub.iterrows():
                ps = ", ".join(f"{c.removeprefix('params.')}={r[c]}" for c in pcols
                               if r[c] is not None and r[c] == r[c])
                lines.append(f"- **{r['tags.mlflow.runName']}** ({r['run_id'][:8]}): {ps}")
            lines += ["", "</details>", ""]
    (REPORTS_DIR / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {REPORTS_DIR / 'experiments.md'} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
