"""
Buoc 1: Tao bo du lieu dung chung (public + private) cho De A - "nguoi nho bi bo sot".

Cach chay (tu thu muc goc repo):
    python scripts/build_shared_data.py --data-dir data --out-dir data --weights data/model.pth

Dau vao:
    data/val2017/*.jpg                                  (anh COCO val2017)
    data/annotations/instances_val2017.json              (nhan goc COCO)

Dau ra:
    data/image_table_public.csv   bang cong khai (dong pool de trong nhan)
    data/detections.json          ket qua detector (chi lop person, score >= 0.5)
    data/detections_raw.json      moi detection person (score >= 0.05) cho feature "re"
    data/embeddings.npy           embedding anh (512-d, chuan hoa L2)
    data/ground_truth.csv         nhan that (chi evaluate.py / visualize.py duoc doc)

Quy tac cua bai toan (khong duoc doi):
    - Detector : Torchvision SSDlite320 MobileNetV3 Large, lop person (label=1)
    - SCORE_THR = 0.5, IOU_THR = 0.5
    - "Nguoi nho": GT bbox co w*h < 32*32 ; bo qua iscrowd=1
    - "Anh loi"  : ton tai >= 1 nguoi nho trong GT ma detector bo sot (IoU < 0.5)
    - SEED = 42
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

SEED = 42
PERSON_LABEL = 1
SCORE_THR = 0.5
RAW_SCORE_THR = 0.05  # nguong thap cho file "raw" dung lam dac trung "re"
IOU_THR = 0.5
SMALL_AREA_THR = 32 * 32
PHASH_DUP_DIST = 5  # haming distance <= 5 coi la anh trung lap (cung "canh")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def iou_matrix(gt: np.ndarray, det: np.ndarray) -> np.ndarray:
    """gt: (N,4), det: (M,4) dinh dang [x1, y1, x2, y2]. Tra ve (N,M)."""
    if len(gt) == 0 or len(det) == 0:
        return np.zeros((len(gt), len(det)), dtype=np.float32)
    lt = np.maximum(gt[:, None, :2], det[None, :, :2])
    rb = np.minimum(gt[:, None, 2:], det[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    agt = np.clip(gt[:, 2] - gt[:, 0], 0, None) * np.clip(gt[:, 3] - gt[:, 1], 0, None)
    adt = np.clip(det[:, 2] - det[:, 0], 0, None) * np.clip(det[:, 3] - det[:, 1], 0, None)
    union = agt[:, None] + adt[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def build_detector(weights_path: str | None):
    """Load SSDlite320 MobileNetV3. Uu tien file .pth local (offline)."""
    if weights_path and Path(weights_path).is_file():
        model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
        print(f"[detector] load weights local: {weights_path}")
    else:
        model = ssdlite320_mobilenet_v3_large(
            weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        )
        print("[detector] load weights tu torchvision hub")
    model.eval()
    return model


@torch.no_grad()
def run_detector(model, img_dir: Path, files: list[str], batch_size: int = 8) -> tuple[dict, dict]:
    """Chay detector tren cac anh.

    Tra ve 2 dict:
      - `det` : chi lop person voi score >= SCORE_THR (dung cho detections.json)
      - `raw` : moi lop person voi score >= RAW_SCORE_THR (dung cho feature "re")
    """
    out: dict[str, dict] = {}
    raw_out: dict[str, dict] = {}
    for i in range(0, len(files), batch_size):
        chunk = files[i : i + batch_size]
        tensors, keep = [], []
        for f in chunk:
            p = img_dir / f
            try:
                img = Image.open(p).convert("RGB")
            except Exception as e:  # anh hong -> bo qua
                print(f"[detector] skip {f}: {e}")
                continue
            tensors.append(torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0)
            keep.append(f)
        if not tensors:
            continue
        preds = model(tensors)
        for f, pr in zip(keep, preds):
            key = str(int(f.split(".")[0]))  # requirement: key JSON la image_id (chuoi)
            boxes, scores, labels = pr["boxes"], pr["scores"], pr["labels"]
            m = (labels == PERSON_LABEL) & (scores >= SCORE_THR)
            out[key] = {
                "boxes": [[round(float(v), 2) for v in b] for b in boxes[m].tolist()],
                "scores": [round(float(s), 4) for s in scores[m].tolist()],
            }
            mr = (labels == PERSON_LABEL) & (scores >= RAW_SCORE_THR)
            raw_out[key] = {
                "boxes": [[round(float(v), 2) for v in b] for b in boxes[mr].tolist()],
                "scores": [round(float(s), 4) for s in scores[mr].tolist()],
            }
        if (i // batch_size) % 25 == 0:
            print(f"[detector] {i + len(chunk)}/{len(files)}", flush=True)
    return out, raw_out


def build_embedder():
    import torchvision

    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    print("[embed] ResNet18 IMAGENET1K_V1 (512-d)")
    return net


@torch.no_grad()
def run_embedder(net, img_dir: Path, files: list[str], batch_size: int = 32) -> np.ndarray:
    from torchvision import transforms

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    feats = []
    for i in range(0, len(files), batch_size):
        chunk = files[i : i + batch_size]
        batch = []
        for f in chunk:
            try:
                img = Image.open(img_dir / f).convert("RGB")
                batch.append(tf(img))
            except Exception:
                batch.append(torch.zeros(3, 224, 224))
        v = net(torch.stack(batch)).numpy().astype(np.float32)
        feats.append(v)
        if (i // batch_size) % 20 == 0:
            print(f"[embed] {i + len(chunk)}/{len(files)}", flush=True)
    emb = np.concatenate(feats, axis=0)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-9)  # chuan hoa L2
    return emb.astype(np.float32)


def cluster_duplicates(img_dir: Path, files: list[str]) -> np.ndarray:
    """Nhom anh trung lap bang pHash de tach dev/pool theo 'canh'."""
    import imagehash
    from PIL import Image

    hashes = []
    for f in files:
        try:
            img = Image.open(img_dir / f).convert("RGB")
            hashes.append(imagehash.phash(img))
        except Exception:
            hashes.append(imagehash.phash(Image.new("RGB", (64, 64))))

    n = len(hashes)
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    bits = np.array([np.asarray(h.hash, dtype=np.uint8).reshape(-1) & 1 for h in hashes])
    for i in range(n):
        d = np.count_nonzero(bits[i + 1:] != bits[i], axis=1)
        for j in np.where(d <= PHASH_DUP_DIST)[0]:
            union(i, i + 1 + int(j))
    roots = np.array([find(i) for i in range(n)])
    _, cluster_id = np.unique(roots, return_inverse=True)
    return cluster_id


def main() -> None:
    ap = argparse.ArgumentParser(description="Tao bo du lieu dung chung cho De A")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--weights", default="data/model.pth", help="file .pth cua SSDlite (tu download)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dev-frac", type=float, default=0.25, help="ty le anh vao tap dev")
    ap.add_argument("--skip-detector", action="store_true",
                    help="dung lai detections.json da co (khong chay lai detector)")
    ap.add_argument("--skip-embed", action="store_true",
                    help="dung lai embeddings.npy da co (khong chay lai embedding)")
    args = ap.parse_args()

    set_seed(SEED)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    img_dir = data_dir / "val2017"
    ann_path = data_dir / "annotations" / "instances_val2017.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not ann_path.is_file():
        raise FileNotFoundError(f"thieu nhan COCO: {ann_path}")

    print("[gt] doc nhan COCO ...")
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    imgs = {im["id"]: im for im in coco["images"]}
    anns_by_img: dict[int, list] = defaultdict(list)
    for a in coco["annotations"]:
        if a.get("iscrowd", 0) == 1:
            continue
        if a.get("category_id") != PERSON_LABEL:
            continue
        anns_by_img[a["image_id"]].append(a)

    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))
    files = [f for f in files if int(f.split(".")[0]) in imgs]
    print(f"[gt] {len(files)} anh COCO val2017")

    # ---------------- detector ----------------
    det_path = out_dir / "detections.json"
    raw_path = out_dir / "detections_raw.json"
    if args.skip_detector and det_path.is_file():
        print("[detector] --skip-detector: dung lai detections.json")
        with open(det_path, "r", encoding="utf-8") as f:
            det = json.load(f)
    else:
        print("[detector] chay SSDlite320 ...")
        model = build_detector(args.weights).to(args.device)
        det, raw = run_detector(model, img_dir, files, batch_size=args.batch_size)
        with open(det_path, "w", encoding="utf-8") as f:
            json.dump(det, f)
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(raw, f)
        print(f"[detector] luu detections.json + detections_raw.json ({len(det)} anh)")

    # ---------------- embedding ----------------
    emb_path = out_dir / "embeddings.npy"
    if args.skip_embed and emb_path.is_file():
        print("[embed] --skip-embed: dung lai embeddings.npy")
        emb = np.load(emb_path)
    else:
        print("[embed] tinh embedding ...")
        net = build_embedder().to(args.device)
        emb = run_embedder(net, img_dir, files)
        np.save(emb_path, emb)
        print(f"[embed] luu embeddings.npy {emb.shape}")

    # ---------------- nhan / bang cong khai ----------------
    rows = []
    for f in files:
        image_id = int(f.split(".")[0])
        anns = anns_by_img.get(image_id, [])
        gt = np.array(
            [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns],
            dtype=np.float32,
        ).reshape(-1, 4)
        areas = (np.clip(gt[:, 2] - gt[:, 0], 0, None) * np.clip(gt[:, 3] - gt[:, 1], 0, None)
                 if len(gt) else np.zeros(0))
        small_mask = areas < SMALL_AREA_THR
        n_person = int(len(gt))
        n_small = int(small_mask.sum())

        key = str(image_id)
        d = det.get(key, det.get(f, {"boxes": [], "scores": []}))
        det_boxes = np.array(d["boxes"], dtype=np.float32).reshape(-1, 4)
        n_det = int(len(det_boxes))

        # so nguoi nho bi bo sot: nguoi nho khong co detection nao IoU >= IOU_THR
        n_small_missed = 0
        if n_small:
            ious = iou_matrix(gt[small_mask], det_boxes)
            matched = ious.max(axis=1) >= IOU_THR if len(det_boxes) else np.zeros(n_small, bool)
            n_small_missed = int((~matched).sum())

        rows.append({
            "image_id": image_id,
            "file": f,
            "n_person": n_person,
            "n_small": n_small,
            "n_small_missed": n_small_missed,
            "n_det": n_det,
            "is_error": int(n_small_missed > 0),
        })

    table = pd.DataFrame(rows)

    # ---------------- tach dev / pool theo "canh" (cluster trung lap) ----------------
    print("[split] nhom anh trung lap de tach dev/pool ...")
    table["cluster_id"] = cluster_duplicates(img_dir, files)
    clusters = np.unique(table["cluster_id"].to_numpy())
    rng = np.random.RandomState(SEED)
    rng.shuffle(clusters)
    n_dev_cluster = int(round(len(clusters) * args.dev_frac))
    dev_clusters = set(clusters[:n_dev_cluster].tolist())
    table["split"] = np.where(table["cluster_id"].isin(dev_clusters), "dev", "pool")

    # ---------------- giu file ----------------
    pub_cols = ["image_id", "file", "n_person", "n_small", "n_small_missed", "n_det", "is_error", "split"]
    public = table.copy()
    mask_pool = public["split"] == "pool"
    for c in ["n_person", "n_small", "n_small_missed", "is_error"]:
        public.loc[mask_pool, c] = np.nan
    public[pub_cols].to_csv(out_dir / "image_table_public.csv", index=False, encoding="utf-8")

    table[["image_id", "split", "is_error"]].to_csv(out_dir / "ground_truth.csv", index=False, encoding="utf-8")

    dev = table[table["split"] == "dev"]
    pool = table[table["split"] == "pool"]
    print(f"[xong] dev={len(dev)} (loi={int(dev['is_error'].sum())}) | "
          f"pool={len(pool)} (loi={int(pool['is_error'].sum())})")
    print(f"[xong] tong anh loi toan bo = {int(table['is_error'].sum())}/{len(table)}")


if __name__ == "__main__":
    main()
