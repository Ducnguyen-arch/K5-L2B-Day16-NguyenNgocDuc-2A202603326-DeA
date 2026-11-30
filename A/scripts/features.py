"""
FEATURE ENGINEERING (dung chung): trich dac trung "re" cho phuong phap chon anh.

Y tuong: loi "bo sot nguoi nho" khong loai, nhung lai de lai dau vet trong
HANH VI CUA DETECTOR. Ba nhom dau vet:

  N1. KHU VUC DETECTOR "KHONG CHAC CHAN"
      Dung cac detection co score < SCORE_THR (0.5) lam "ung vien nguoi nho".
      Mot anh co nhieu ung vien nho diem thap => co nguoi nho thuoc nho nhat
      ma detector run re -> kha nang loi cao.
      => n_low_score, n_low_score_small, low_score_min_area, ...

  N2. KICH THUOC TUONG DOI
      Bbox nho nhat cua detector so voi anh; so nguoi nho "lat lo" giua nguoi lon.
      => det_min_area, det_max_area, det_area_ratio, frac_small_det, ...

  N3. DO TIN CAY
      => det_max_score, det_mean_score, det_score_gap, ...

Tinh chi tu detections.json / detections_raw.json -> KHONG dung nhan.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SCORE_THR = 0.5
SMALL_AREA = 32 * 32
TINY_AREA = 16 * 16
MEDIUM_AREA = 96 * 96


def _safe(v: float, default: float = 0.0) -> float:
    return float(v) if np.isfinite(v) else default


def image_features(det: dict) -> dict:
    """Trich dac trung cho 1 anh tu dict detection cua SSDlite.

    `det` co dang {"boxes": [[x1,y1,x2,y2],...], "scores": [...]}
    """
    boxes = np.asarray(det.get("boxes", []), dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(det.get("scores", []), dtype=np.float32).reshape(-1)

    n_det = len(boxes)
    f: dict[str, float] = {}

    # ---------- N2: kich thuoc ----------
    if n_det == 0:
        w = h = area = np.zeros(0, dtype=np.float32)
    else:
        w = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
        h = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
        area = w * h

    small = area < SMALL_AREA
    tiny = area < TINY_AREA
    medium = (area >= SMALL_AREA) & (area < MEDIUM_AREA)
    large = area >= MEDIUM_AREA

    f["n_det"] = float(n_det)
    f["n_small_det"] = float(small.sum())
    f["n_tiny_det"] = float(tiny.sum())
    f["n_medium_det"] = float(medium.sum())
    f["n_large_det"] = float(large.sum())
    f["frac_small_det"] = float(small.sum() / n_det) if n_det else 0.0
    f["frac_tiny_det"] = float(tiny.sum() / n_det) if n_det else 0.0
    f["det_min_area"] = float(area.min()) if n_det else 0.0
    f["det_max_area"] = float(area.max()) if n_det else 0.0
    f["det_med_area"] = float(np.median(area)) if n_det else 0.0
    f["det_mean_area"] = float(area.mean()) if n_det else 0.0
    f["det_min_w"] = float(w.min()) if n_det else 0.0
    f["det_min_h"] = float(h.min()) if n_det else 0.0
    # nguoi nho "lat lo" giua nguoi lon: viet dinh khac biet
    f["det_area_ratio_min_mean"] = _safe(area.min() / max(area.mean(), 1e-9)) if n_det else 0.0
    f["det_area_ratio_min_max"] = _safe(area.min() / max(area.max(), 1e-9)) if n_det else 0.0
    # co nguoi lon + nguoi nho cung ton tai -> nguoi nho de bi bo sot
    f["has_large_and_small"] = float(bool(large.any() and small.any()))

    # ---------- do tin cay ----------
    if n_det:
        f["det_max_score"] = float(scores.max())
        f["det_mean_score"] = float(scores.mean())
        f["det_min_score"] = float(scores.min())
        f["det_score_std"] = float(scores.std())
        f["det_max_score_small"] = float(scores[small].max()) if small.any() else 0.0
        f["det_mean_score_small"] = float(scores[small].mean()) if small.any() else 0.0
        f["det_mean_score_large"] = float(scores[large].mean()) if large.any() else 0.0
        # phan biet giua nguoi lon (tin cay) va nguoi nho (it tin cay)
        f["det_score_gap"] = f["det_mean_score_large"] - f["det_mean_score_small"]
    else:
        for c in [
            "det_max_score", "det_mean_score", "det_min_score", "det_score_std",
            "det_max_score_small", "det_mean_score_small", "det_mean_score_large",
            "det_score_gap",
        ]:
            f[c] = 0.0

    # ---------- N1: vung "khong chac chan" ----------
    # so khung detector VUA TIM ra nhung diem thap -> dau hieu nguoi nho bi run re
    low = scores < SCORE_THR
    f["n_low_score"] = float(low.sum())
    f["frac_low_score"] = float(low.sum() / n_det) if n_det else 0.0
    f["n_low_score_small"] = float((low & small).sum())
    f["n_low_score_tiny"] = float((low & tiny).sum())
    f["low_score_min_area"] = float(area[low].min()) if low.any() else 0.0
    f["low_score_mean_score"] = float(scores[low].mean()) if low.any() else 0.0
    f["low_score_max_score"] = float(scores[low].max()) if low.any() else 0.0

    return f


FEATURE_COLS = [
    "n_det", "n_small_det", "n_tiny_det", "n_medium_det", "n_large_det",
    "frac_small_det", "frac_tiny_det", "det_min_area", "det_max_area",
    "det_med_area", "det_mean_area", "det_min_w", "det_min_h",
    "det_area_ratio_min_mean", "det_area_ratio_min_max", "has_large_and_small",
    "det_max_score", "det_mean_score", "det_min_score", "det_score_std",
    "det_max_score_small", "det_mean_score_small", "det_mean_score_large",
    "det_score_gap",
    "n_low_score", "frac_low_score", "n_low_score_small", "n_low_score_tiny",
    "low_score_min_area", "low_score_mean_score", "low_score_max_score",
]


def load_detection_features(table: pd.DataFrame, det_path: str | Path) -> pd.DataFrame:
    """Tra ve DataFrame dac trung, cung thu tu dong voi `table`."""
    with open(det_path, "r", encoding="utf-8") as fh:
        dets = json.load(fh)
    rows = []
    # Luu y: detections.json co the dung key la ten file hoac image_id (chuoi)
    for _, row in table.iterrows():
        key_file = str(row["file"])
        key_id = str(int(row["image_id"]))
        d = dets.get(key_file, dets.get(key_id, {"boxes": [], "scores": []}))
        rows.append(image_features(d))
    return pd.DataFrame(rows, index=table.index)


def load_all_detection_features(table: pd.DataFrame, det_path: str | Path) -> pd.DataFrame:
    """Tuong du tren nhung giu them dac trung tu file `detections_raw.json` (neu co).

    File `detections_raw.json` chua moi detection person voi score >= 0.05
    (thap hon SCORE_THR) => "ung vien nguoi nho" ma detector run re.
    """
    feats = load_detection_features(table, det_path)
    raw_path = Path(det_path).with_name("detections_raw.json")
    if raw_path.is_file():
        with open(raw_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        rows = []
        for _, row in table.iterrows():
            key_file = str(row["file"])
            key_id = str(int(row["image_id"]))
            d = raw.get(key_file, raw.get(key_id, {"boxes": [], "scores": []}))
            rows.append(image_features(d))
        feats_raw = pd.DataFrame(rows, index=table.index)
        feats = pd.concat([feats, feats_raw.add_prefix("raw_")], axis=1)
    return feats
