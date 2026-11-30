"""
Minh hoa ket qua: ve GT (nguoi nho) va detection cua detector tren 1 anh,
va ve bieu do so sanh ty le loi giua cac phuong phap.

Cach chay:
    # Ve bang chung 1 anh (dung ground_truth.csv de kiem chung nhan)
    python scripts/visualize.py --image-id 139 --out results/fig_139.png

    # Ve bieu do so sanh
    python scripts/visualize.py --compare selections/duc_random_k100.csv selections/duc_proposed_k100.csv --out results/compare.png

Chi doc ground_truth.csv + annotations (khong dung nhan de "chon" anh).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
PERSON_LABEL = 1
IOU_THR = 0.5
SMALL_AREA = 32 * 32


def iou_matrix(gt: np.ndarray, det: np.ndarray) -> np.ndarray:
    if len(gt) == 0 or len(det) == 0:
        return np.zeros((len(gt), len(det)), dtype=np.float32)
    lt = np.maximum(gt[:, None, :2], det[None, :, :2])
    rb = np.minimum(gt[:, None, 2:], det[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    agt = np.clip(gt[:, 2] - gt[:, 0], 0, None) * np.clip(gt[:, 3] - gt[:, 1], 0, None)
    adt = np.clip(det[:, 2] - det[:, 0], 0, None) * np.clip(det[:, 3] - det[:, 1], 0, None)
    return inter / np.maximum(agt[:, None] + adt[None, :] - inter, 1e-9)


def load_gt_for_image(ann_path: Path, image_id: int) -> np.ndarray:
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    anns = [
        a for a in coco["annotations"]
        if a["image_id"] == image_id
        and a.get("iscrowd", 0) == 0
        and a.get("category_id") == PERSON_LABEL
    ]
    return np.array(
        [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns],
        dtype=np.float32,
    ).reshape(-1, 4)


def plot_one(image_id: int, img_dir: Path, ann_path: Path, det_path: Path, out: Path) -> int:
    """Ve 1 anh. Tra ve so nguoi nho bi bo sot (de chon anh minh hoa)."""
    from PIL import Image

    gt = load_gt_for_image(ann_path, image_id)
    with open(det_path, "r", encoding="utf-8") as f:
        dets = json.load(f)
    d = dets.get(str(image_id), {"boxes": [], "scores": []})
    det_boxes = np.array(d["boxes"], dtype=np.float32).reshape(-1, 4)
    det_scores = np.array(d["scores"], dtype=np.float32)

    img = Image.open(img_dir / f"{image_id:012d}.jpg").convert("RGB")

    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    ax.imshow(img)
    ax.set_axis_off()

    n_small_missed = 0
    if len(gt):
        wh = np.clip(gt[:, 2] - gt[:, 0], 0, None) * np.clip(gt[:, 3] - gt[:, 1], 0, None)
        small = wh < SMALL_AREA
        if small.any():
            ious = iou_matrix(gt[small], det_boxes)
            matched = ious.max(axis=1) >= IOU_THR if len(det_boxes) else np.zeros(int(small.sum()), bool)
            n_small_missed = int((~matched).sum())
            matched_all = np.zeros(len(gt), bool)
            matched_all[small] = matched
        else:
            matched_all = np.zeros(len(gt), bool)

        for i, b in enumerate(gt):
            x1, y1, x2, y2 = b
            if small[i]:
                if not matched_all[i]:
                    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                                   fill=False, edgecolor="red", linewidth=2.5))
                    ax.text(x1, max(y1 - 4, 0), f"nho-bi-bo-sot {wh[i]:.0f}px",
                            color="red", fontsize=8, weight="bold")
                else:
                    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                                   fill=False, edgecolor="orange", linewidth=1.8))
            else:
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                               fill=False, edgecolor="lime", linewidth=1.5))

    for b, s in zip(det_boxes, det_scores):
        x1, y1, x2, y2 = b
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       fill=False, edgecolor="deepskyblue", linewidth=1.8))
        ax.text(x1, max(y1 - 3, 0), f"{s:.2f}", color="deepskyblue", fontsize=7)

    ax.set_title(
        f"image_id={image_id} | detector boxes={len(det_boxes)} | "
        f"nguoi nho bi bo sot={n_small_missed}",
        fontsize=12,
    )
    handles = [
        patches.Patch(edgecolor="red", facecolor="none", linewidth=2.5, label="GT nguoi nho BI BO SOT"),
        patches.Patch(edgecolor="orange", facecolor="none", linewidth=1.8, label="GT nguoi nho (da tim)"),
        patches.Patch(edgecolor="lime", facecolor="none", linewidth=1.5, label="GT nguoi lon"),
        patches.Patch(edgecolor="deepskyblue", facecolor="none", linewidth=1.8,
                      label="Detection SSDlite (score>=0.5)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[visualize] da luu -> {out} (nguoi nho bi bo sot = {n_small_missed})")
    return n_small_missed


def plot_compare(sel_paths: list[str], gt_path: Path, out: Path) -> None:
    gt = pd.read_csv(gt_path).set_index("image_id")
    names, rates, counts = [], [], []
    for p in sel_paths:
        sel = pd.read_csv(p)
        m = sel.merge(gt, left_on="image_id", right_index=True, how="left")
        names.append(Path(p).stem)
        counts.append(int((m["is_error"] == 1).sum()))
        rates.append((m["is_error"] == 1).mean() * 100)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = ["#999999" if "random" in n.lower() else "#1f77b4" for n in names]
    bars = ax.bar(names, rates, color=colors)
    for b, c, r in zip(bars, counts, rates):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.4, f"{c} anh\n({r:.1f}%)",
                ha="center", fontsize=10, weight="bold")
    ax.set_ylabel("Ty le anh co loi (%)")
    ax.set_title(f"Ty le anh co loi trong K={len(pd.read_csv(sel_paths[0]))} anh da chon")
    ax.set_ylim(0, max(rates) * 1.3 + 2)
    ax.grid(axis="y", alpha=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[visualize] da luu -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Minh hoa ket qua")
    ap.add_argument("--image-id", type=int, default=None)
    ap.add_argument("--img-dir", default="data/val2017")
    ap.add_argument("--annotations", default="data/annotations/instances_val2017.json")
    ap.add_argument("--detections", default="data/detections.json")
    ap.add_argument("--ground-truth", default="data/ground_truth.csv")
    ap.add_argument("--compare", nargs="*", default=None)
    ap.add_argument("--out", default="results/figure.png")
    args = ap.parse_args()

    if args.compare:
        plot_compare(args.compare, Path(args.ground_truth), Path(args.out))
    if args.image_id is not None:
        plot_one(args.image_id, Path(args.img_dir), Path(args.annotations),
                 Path(args.detections), Path(args.out))


if __name__ == "__main__":
    main()
