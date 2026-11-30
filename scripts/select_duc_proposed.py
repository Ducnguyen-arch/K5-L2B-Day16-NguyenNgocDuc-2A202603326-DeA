"""
Phuong phap 2 (PROPOSED): "Detector-behavior + embedding" chon anh co kha nang
chua nguoi nho bi bo sot, khoi tao bang DEV co nhan.

Y tuong (4 buoc):
  1. FEATURE "RE" (khong can nhan): suy ra tu detections.json / detections_raw.json
     - Vung detector "khong chac chan": so khung person diem thap (0.05 <= s < 0.5),
       so khung nho/tiny trong nhom do, dien tich nho nhat, tin cay trung binh.
       => Dung vi "nguoi nho bi bo sot" chinh la mot khung detector run re.
     - Kich thuoc tuong doi: so khung nho, ty le khung nho, dien tich nho nhat,
       khe gap dien tich nho nhat / lon nhat, co cap "nguoi lon + nguoi nho".
     - Do tin cay: max/mean/std score, score cua nhom nho, khe gap lon - nho.
  2. DEV-SEED: tren split == "dev" (noi is_error DUOC phep dung), huan luyen mo hinh
     phan loai (Logistic Regression + Gradient Boosting) de uoc luong xac suat
     "anh co loi". Du doan cho anh pool -> p_model.
  3. NEIGHBOR (embedding): do tuong dong cosine giua anh pool va anh DEV DA BIET
     CO LOI. Anh giong anh loi -> p_neighbor cao.
  4. FUSION: score = w * p_model + (1-w) * p_neighbor. Trong so w chon bang
     cross-validation tren DEV (khong dung nhan cua pool).

Cach chay:
    python scripts/select_duc_proposed.py --k 100 --out selections/duc_proposed_k100.csv

Quy tac khong doi:
    - SEED = 42
    - Script chi doc: image_table_public.csv, detections.json, embeddings.npy
      (va detections_raw.json - cung san sinh tu detector, KHONG chua nhan)
    - is_error chi dung tren split == "dev"
    - Chi chon anh tu split == "pool"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import load_all_detection_features  # noqa: E402

SEED = 42


def make_models(seed: int = SEED):
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, C=1.0, random_state=seed),
    )
    gbm = GradientBoostingClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.9, random_state=seed,
    )
    return [("lr", lr), ("gbm", gbm)]


def neighbor_scores(emb: np.ndarray, dev_idx: np.ndarray, ydev: np.ndarray,
                    pool_idx: np.ndarray, topm: int = 50) -> np.ndarray:
    """p_neighbor: xac suat 'gan nguoi loi'.

    Voi moi anh pool, lay topm anh DEV giong nhat (cosine similarity tren
    embedding da chuan hoa L2) BIET LA CO LOI -> cao.
    Chi dung nhan cua DEV.
    """
    if len(dev_idx) == 0:
        return np.zeros(len(pool_idx))
    mask = ydev == 1
    if not mask.any():
        return np.zeros(len(pool_idx))
    S = emb[pool_idx] @ emb[dev_idx[mask]].T          # (n_pool, n_err_dev)
    k = min(topm, S.shape[1])
    part = np.clip(np.partition(S, -k, axis=1)[:, -k:], 0.0, None)
    sim = part.mean(axis=1)
    if sim.max() > sim.min():
        sim = (sim - sim.min()) / (sim.max() - sim.min())
    return sim


def cv_neighbor(emb_dev: np.ndarray, y_tr: np.ndarray, emb_va: np.ndarray,
                topm: int) -> np.ndarray:
    """p_neighbor tinh trong fold CV (chi dung nhan cua tap train)."""
    out = np.zeros(len(emb_va))
    if (y_tr == 1).sum() == 0:
        return out
    S = emb_va @ emb_dev[y_tr == 1].T
    k = min(topm, S.shape[1])
    out = np.clip(np.partition(S, -k, axis=1)[:, -k:], 0.0, None).mean(axis=1)
    if out.max() > out.min():
        out = (out - out.min()) / (out.max() - out.min())
    return out


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")[:k]
    return float(y[order].mean()) if len(order) else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Phuong phap de xuat chon anh co loi")
    ap.add_argument("--table", default="data/image_table_public.csv")
    ap.add_argument("--detections", default="data/detections.json")
    ap.add_argument("--embeddings", default="data/embeddings.npy")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--out", default=None)
    ap.add_argument("--w-model", type=float, default=None,
                    help="trong so p_model (mac dinh: chon bang CV tren dev)")
    ap.add_argument("--topm", type=int, default=50)
    args = ap.parse_args()

    table = pd.read_csv(args.table)
    emb = np.load(args.embeddings)
    if len(emb) != len(table):
        raise SystemExit(
            f"embeddings.npy ({len(emb)}) khong khop image_table_public.csv ({len(table)})"
        )

    feats = load_all_detection_features(table, Path(args.detections))
    X = feats[list(feats.columns)].to_numpy(dtype=np.float32)

    dev_mask = (table["split"] == "dev").to_numpy()
    pool_mask = (table["split"] == "pool").to_numpy()
    dev_idx = np.where(dev_mask)[0]
    pool_idx = np.where(pool_mask)[0]
    if len(pool_idx) < args.k:
        raise SystemExit(f"pool chi co {len(pool_idx)} anh < K={args.k}")

    # ---- nhan CHI dung tren dev ----
    ydev = table.loc[dev_mask, "is_error"].to_numpy(dtype=int)
    print(f"[proposed] dev={len(dev_idx)} (loi={int(ydev.sum())}) | pool={len(pool_idx)}")
    print(f"[proposed] so dac trung: {X.shape[1]}")

    # ---------------- 1. p_model (oob tren dev) ----------------
    models = make_models()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(dev_idx))
    for tr, va in skf.split(X[dev_idx], ydev):
        preds = []
        for _, mdl in models:
            m = clone(mdl)
            m.fit(X[dev_idx][tr], ydev[tr])
            preds.append(m.predict_proba(X[dev_idx][va])[:, 1])
        oof[va] = np.mean(preds, axis=0)

    try:
        auc_dev = roc_auc_score(ydev, oof)
    except Exception:
        auc_dev = float("nan")
    print(f"[proposed] AUC oob tren dev = {auc_dev:.4f}")

    # ---------------- 2. chon trong so fusion bang CV tren dev ----------------
    emb_dev = emb[dev_idx]
    best_w, best_p = 0.5, -1.0
    kk = min(args.k, len(dev_idx))
    for w in np.arange(0.0, 1.01, 0.1):
        vals = []
        for tr, va in skf.split(X[dev_idx], ydev):
            pn = cv_neighbor(emb_dev[tr], ydev[tr], emb_dev[va], args.topm)
            comb = w * oof[va] + (1 - w) * pn
            vals.append(precision_at_k(ydev[va], comb, kk))
        p = float(np.mean(vals))
        if p > best_p:
            best_w, best_p = float(w), p
    w = args.w_model if args.w_model is not None else best_w
    print(f"[proposed] w_model={w:.2f} (CV precision@k tren dev = {best_p:.4f})")

    # ---------------- 3. train lai toan bo dev -> predict pool ----------------
    p_model = np.zeros(len(pool_idx))
    for _, mdl in models:
        m = clone(mdl)
        m.fit(X[dev_idx], ydev)
        p_model += m.predict_proba(X[pool_idx])[:, 1]
    p_model /= len(models)
    print(f"[proposed] p_model: mean={p_model.mean():.4f} max={p_model.max():.4f} std={p_model.std():.4f}")

    # ---------------- 4. p_neighbor tren pool ----------------
    p_nn = neighbor_scores(emb, dev_idx, ydev, pool_idx, topm=args.topm)
    print(f"[proposed] p_neighbor: mean={p_nn.mean():.4f} max={p_nn.max():.4f}")

    # ---------------- 5. fusion + chon K ----------------
    score = w * p_model + (1 - w) * p_nn
    order = np.argsort(-score, kind="stable")[: args.k]
    sel = table.iloc[pool_idx[order]].copy().reset_index(drop=True)
    sel["rank"] = np.arange(1, len(sel) + 1)
    sel["score"] = np.round(score[order], 6)

    out = Path(args.out) if args.out else Path("selections") / f"duc_proposed_k{args.k}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sel[["image_id", "rank", "score"]].to_csv(out, index=False, encoding="utf-8")
    print(f"[proposed] da luu {len(sel)} anh -> {out}")
    print(sel[["image_id", "rank", "score"]].head(10).to_string(index=False))

    # ==== DEBUG: luu score cho TOAN BO pool (chi dung de kiem chung, KHONG phai file chon) ====
    dbg = table.iloc[pool_idx].copy()
    dbg["score"] = np.round(score, 6)
    dbg[["image_id", "score"]].to_csv(
        Path("results") / "proposed_all_pool_scores.csv", index=False, encoding="utf-8"
    )


if __name__ == "__main__":
    main()
