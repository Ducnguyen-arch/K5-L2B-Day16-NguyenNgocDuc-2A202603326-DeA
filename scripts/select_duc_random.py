"""
Phuong phap 1 (BASELINE): chon ngau nhien K anh tu kho pool.

Cach chay:
    python scripts/select_duc_random.py --k 100 --out selections/duc_random_k100.csv

Quy tac:
    - SEED = 42 (co dinh)
    - Chi chon tu split == "pool"
    - Khong dung bat ky nhan GT / is_error nao
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser(description="Chon ngau nhien K anh tu pool (baseline)")
    ap.add_argument("--table", default="data/image_table_public.csv")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--out", default=None, help="duong dan file csv ket qua")
    args = ap.parse_args()

    rng = np.random.RandomState(SEED)
    table = pd.read_csv(args.table)
    pool = table[table["split"] == "pool"].reset_index(drop=True)
    if len(pool) < args.k:
        raise SystemExit(f"pool chi co {len(pool)} anh < K={args.k}")

    pick = rng.choice(len(pool), size=args.k, replace=False)
    pick = np.sort(pick)
    sel = pool.iloc[pick].copy()
    sel = sel.assign(rank=np.arange(1, len(sel) + 1), score=1.0)

    out = Path(args.out) if args.out else Path("selections") / f"duc_random_k{args.k}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sel[["image_id", "rank", "score"]].to_csv(out, index=False, encoding="utf-8")
    print(f"[random] da luu {len(sel)} anh -> {out}")
    print(sel[["image_id", "rank", "score"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
