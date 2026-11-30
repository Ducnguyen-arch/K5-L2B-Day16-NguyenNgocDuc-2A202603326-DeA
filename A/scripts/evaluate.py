"""
Danh gia cac phuong phap chon anh (chi doc ground_truth.csv de kiem chung nhan).

Cach chay:
    python scripts/evaluate.py --selections selections/duc_random_k100.csv selections/duc_proposed_k100.csv --k 100

Ket qua:
    - Ty le anh co loi (is_error=1) trong K anh da chon, cho tung phuong phap
    - Chenh lech so voi baseline (random)
    - AUC / precision@k tren POOL (dung ground_truth.csv)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def main() -> None:
    ap = argparse.ArgumentParser(description="Danh gia danh sach anh da chon")
    ap.add_argument("--ground-truth", default="data/ground_truth.csv")
    ap.add_argument("--selections", nargs="+", required=True,
                    help="cac file selections/<ten>_k<K>.csv")
    ap.add_argument("--k", type=int, default=None, help="K dung de chon (mac dinh: suy tu ten file)")
    ap.add_argument("--out", default="results/evaluation.csv")
    args = ap.parse_args()

    gt = pd.read_csv(args.ground_truth).set_index("image_id")
    rows = []
    baseline_rate = None
    extra = []

    for sel_path in args.selections:
        sel = pd.read_csv(sel_path)
        name = Path(sel_path).stem
        merged = sel.merge(gt, left_on="image_id", right_index=True, how="left")
        if "split" in merged.columns:
            bad = merged[merged["split"] != "pool"]
            if len(bad):
                raise SystemExit(f"{name}: co {len(bad)} anh khong thuoc split=pool")
        y = merged["is_error"].fillna(-1).to_numpy(dtype=int)
        if (y < 0).any():
            raise SystemExit(f"{name}: thieu nhan cho {int((y < 0).sum())} anh")

        n = len(merged)
        n_err = int((y == 1).sum())
        rate = n_err / n if n else 0.0
        rows.append({
            "method": name,
            "k": n,
            "n_error": n_err,
            "error_rate": round(rate, 4),
            "error_rate_pct": round(rate * 100, 2),
        })
        if baseline_rate is None:
            baseline_rate = rate

        # AUC tren toan bo POOL (chi mang tinh minh hoa, khong dung de chon)
        pool_gt = gt[gt["split"] == "pool"]
        pool_y = pool_gt["is_error"].to_numpy(dtype=int)
        if name.startswith("duc_proposed") and len(np.unique(pool_y)) > 1:
            sc = pd.read_csv("results/proposed_all_pool_scores.csv").set_index("image_id")
            allsc = pool_gt.index.to_series().map(sc["score"]).to_numpy()
            if np.isfinite(allsc).all():
                extra.append((name, roc_auc_score(pool_y, allsc),
                              average_precision_score(pool_y, allsc)))

    res = pd.DataFrame(rows)
    res["diff_vs_baseline_pp"] = ((res["error_rate"] - baseline_rate) * 100).round(2)

    print("=" * 72)
    print(res.to_string(index=False))
    print("=" * 72)
    for name, auc, ap_ in extra:
        print(f"AUC (pool, score-based) {name}: AUC={auc:.4f} AP={ap_:.4f}")
    if baseline_rate is not None:
        print(f"\nBaseline (random) = {baseline_rate * 100:.2f}% loi")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False, encoding="utf-8")
    print(f"[evaluate] da luu -> {out}")


if __name__ == "__main__":
    main()
