"""Hàm dùng chung cho Day 16 · Đề A: tìm ảnh có người nhỏ bị detector bỏ sót.

- Đọc dataset dạng YOLO (Roboflow "YOLOv5/v8/v11" export hoặc layout Ultralytics)
  hoặc COCO JSON (Roboflow "COCO" export).
- Chạy YOLOX (ONNX) bằng onnxruntime, nếu không có thì dùng cv2.dnn.
- IoU, ghép cặp tham lam (greedy) giữa nhãn gốc và dự đoán.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PERSON_NAMES = {"person", "people", "human", "humans", "pedestrian", "persons", "nguoi"}
COCO_PERSON_ID = 0  # lớp 0 trong 80 lớp COCO mà YOLOX được huấn luyện

LAB_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Cấu hình
# --------------------------------------------------------------------------- #
def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else LAB_ROOT / "config.json"
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["_path"] = str(path)
    return cfg


def lab_path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else LAB_ROOT / q


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    split: str            # train / valid / test theo nguồn
    image_path: Path
    source_item_id: str   # tên tệp tại nguồn
    group_id: str         # ảnh gốc trước khi Roboflow tăng cường
    width: int = 0
    height: int = 0
    # nhãn người: [x1, y1, x2, y2] pixel. Chỉ đọc ở bước tune (dev) và verify (pool).
    gt_boxes: list = field(default_factory=list)


_RF_SUFFIX = re.compile(r"\.rf\.[0-9a-f]{16,}$", re.I)


def group_from_name(stem: str) -> str:
    """Roboflow đặt tên '<gốc>_jpg.rf.<hash>.jpg'. Mọi bản tăng cường của một ảnh
    gốc có chung phần '<gốc>' → dùng làm group_id để tránh rò rỉ giữa dev và pool."""
    g = _RF_SUFFIX.sub("", stem)
    g = re.sub(r"_(jpg|jpeg|png|bmp|webp)$", "", g, flags=re.I)
    return g


def _img_size(path: Path) -> tuple[int, int]:
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError(f"Không đọc được ảnh {path}")
    return im.shape[1], im.shape[0]


def _read_yolo_names(root: Path) -> list[str] | None:
    for name in ("data.yaml", "data.yml", "dataset.yaml"):
        p = root / name
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"names\s*:\s*\[(.*?)\]", txt, re.S)
            if m:
                return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
            m = re.search(r"names\s*:\s*\n((?:\s+.*\n?)+)", txt)
            if m:
                out = []
                for line in m.group(1).splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    if ":" in line:          # dạng "0: person"
                        out.append(line.split(":", 1)[1].strip().strip("'\""))
                    elif line.startswith("-"):
                        out.append(line[1:].strip().strip("'\""))
                    else:
                        break
                return out or None
    return None


def person_class_ids(names: list[str] | None, override: list | None) -> set[int] | None:
    """Trả về tập id lớp coi là 'người'. None = mọi lớp (dataset một lớp)."""
    if override:
        return {int(x) for x in override}
    if not names:
        return None
    ids = {i for i, n in enumerate(names) if n.strip().lower() in PERSON_NAMES}
    if ids:
        return ids
    if len(names) == 1:
        return {0}
    raise ValueError(f"Không biết lớp nào là người trong {names}; đặt dataset.person_class_ids trong config.json")


def _find_split_dirs(root: Path) -> dict[str, dict]:
    """Nhận diện layout, trả {split: {'images': dir, 'labels': dir|None, 'coco': json|None}}."""
    out = {}
    # Roboflow: root/<split>/images + labels  hoặc root/<split>/_annotations.coco.json
    for sp in ("train", "valid", "val", "test"):
        d = root / sp
        if not d.is_dir():
            continue
        coco = d / "_annotations.coco.json"
        if coco.exists():
            out[sp] = {"images": d, "labels": None, "coco": coco}
        elif (d / "images").is_dir():
            out[sp] = {"images": d / "images", "labels": d / "labels", "coco": None}
    if out:
        return out
    # Ultralytics: root/images/<split>, root/labels/<split>
    if (root / "images").is_dir():
        for d in sorted((root / "images").iterdir()):
            if d.is_dir():
                out[d.name] = {"images": d, "labels": root / "labels" / d.name, "coco": None}
    if not out:
        raise FileNotFoundError(f"Không nhận ra cấu trúc dataset trong {root}")
    return out


def load_dataset(root: str | os.PathLike, person_override=None, with_labels=True) -> list[Sample]:
    """Đọc toàn bộ dataset. with_labels=False → không đọc tệp nhãn (dùng cho bước
    suy luận / chọn ảnh, mô phỏng kho chưa gán nhãn)."""
    root = Path(root)
    splits = _find_split_dirs(root)
    names = _read_yolo_names(root)
    pids = person_class_ids(names, person_override) if names or person_override else None
    samples: list[Sample] = []
    for sp, info in splits.items():
        if info["coco"] is not None:
            samples += _load_coco_split(sp, info, person_override, with_labels)
            continue
        for img in sorted(info["images"].iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            s = Sample(split=sp, image_path=img, source_item_id=img.name, group_id=group_from_name(img.stem))
            s.width, s.height = _img_size(img)
            if with_labels:
                lab = (info["labels"] / (img.stem + ".txt")) if info["labels"] else None
                if lab is not None and lab.exists():
                    for line in lab.read_text().split("\n"):
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        c = int(float(parts[0]))
                        if pids is not None and c not in pids:
                            continue
                        vals = list(map(float, parts[1:]))
                        if len(vals) == 4:            # cx cy w h (chuẩn hoá)
                            cx, cy, w, h = vals
                            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                        else:                          # polygon (segmentation) → bbox
                            xs, ys = vals[0::2], vals[1::2]
                            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                        s.gt_boxes.append([x1 * s.width, y1 * s.height, x2 * s.width, y2 * s.height])
            samples.append(s)
    return samples


def _load_coco_split(sp, info, person_override, with_labels) -> list[Sample]:
    data = json.loads(Path(info["coco"]).read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data.get("categories", [])}
    if person_override:
        pids = {int(x) for x in person_override}
    else:
        pids = {i for i, n in cats.items() if n.strip().lower() in PERSON_NAMES}
        if not pids:
            # Roboflow thường có 1 category "cha" (supercategory) + 1 lớp thật
            leaf = [i for i, n in cats.items() if not any(c.get("supercategory") == n for c in data["categories"])]
            pids = set(leaf) if len(leaf) == 1 else set(cats)
    anns_by_img: dict[int, list] = {}
    if with_labels:
        for a in data.get("annotations", []):
            if a.get("iscrowd", 0) or a["category_id"] not in pids:
                continue
            x, y, w, h = a["bbox"]
            anns_by_img.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    out = []
    for im in data["images"]:
        p = Path(info["images"]) / im["file_name"]
        s = Sample(split=sp, image_path=p, source_item_id=im["file_name"],
                   group_id=group_from_name(Path(im["file_name"]).stem),
                   width=im.get("width") or 0, height=im.get("height") or 0)
        if not s.width:
            s.width, s.height = _img_size(p)
        s.gt_boxes = anns_by_img.get(im["id"], [])
        out.append(s)
    return out


def sample_id_for(s: Sample) -> str:
    """sample_id ổn định, ngắn: <split>-<12 ký tự sha1 của tên tệp>."""
    h = hashlib.sha1(f"{s.split}/{s.source_item_id}".encode()).hexdigest()[:12]
    return f"{s.split}-{h}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows: list[dict], fieldnames: list[str]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


# --------------------------------------------------------------------------- #
# Hình học
# --------------------------------------------------------------------------- #
def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    u = box_area(a) + box_area(b) - inter
    return inter / u if u > 0 else 0.0


def iou_matrix(A, B) -> np.ndarray:
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    A = np.asarray(A, float)[:, None, :]
    B = np.asarray(B, float)[None, :, :]
    ix1 = np.maximum(A[..., 0], B[..., 0]); iy1 = np.maximum(A[..., 1], B[..., 1])
    ix2 = np.minimum(A[..., 2], B[..., 2]); iy2 = np.minimum(A[..., 3], B[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (A[..., 2] - A[..., 0]) * (A[..., 3] - A[..., 1])
    bb = (B[..., 2] - B[..., 0]) * (B[..., 3] - B[..., 1])
    return inter / np.maximum(aa + bb - inter, 1e-9)


def greedy_match(gt, preds, iou_thr: float) -> list[int]:
    """Ghép một-một kiểu COCO: duyệt dự đoán theo điểm giảm dần, mỗi dự đoán lấy nhãn
    chưa ghép có IoU lớn nhất ≥ iou_thr. Trả về chỉ số dự đoán cho từng nhãn (-1 = bỏ sót)."""
    match = [-1] * len(gt)
    if not gt or not preds:
        return match
    order = sorted(range(len(preds)), key=lambda i: -preds[i][4])
    M = iou_matrix(gt, [p[:4] for p in preds])
    for pi in order:
        best, bj = iou_thr, -1
        for gj in range(len(gt)):
            if match[gj] == -1 and M[gj, pi] >= best:
                best, bj = M[gj, pi], gj
        if bj >= 0:
            match[bj] = pi
    return match


def is_small(box, cfg_target: dict) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    if min(w, h) < cfg_target["min_side_px"]:
        return False
    rule = cfg_target["small_rule"]
    if rule == "area":
        return w * h < cfg_target["small_px"] ** 2
    if rule == "height":
        return h < cfg_target["small_px"]
    raise ValueError(rule)


def is_ignored_tiny(box, cfg_target: dict) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    return min(w, h) < cfg_target["min_side_px"]


def target_failure(gt_boxes, base_preds, cfg) -> dict:
    """Định nghĩa lỗi mục tiêu: ảnh có ≥1 người nhỏ (nhãn gốc) mà detector
    (ngưỡng tin cậy conf_thr) không có khung nào ghép được với IoU ≥ iou_thr."""
    t = cfg["target"]
    preds = [p for p in base_preds if p[4] >= t["conf_thr"]]
    match = greedy_match(gt_boxes, preds, t["iou_thr"])
    small_idx = [i for i, b in enumerate(gt_boxes) if is_small(b, t)]
    missed = [i for i in small_idx if match[i] == -1]
    return {
        "n_person": len(gt_boxes),
        "n_small": len(small_idx),
        "n_small_missed": len(missed),
        "missed_idx": missed,
        "small_idx": small_idx,
        "match": match,
        "failure": len(missed) > 0,
    }


# --------------------------------------------------------------------------- #
# Detector YOLOX ONNX
# --------------------------------------------------------------------------- #
class YoloxDetector:
    """YOLOX (Megvii, Apache-2.0) đã huấn luyện trên COCO, xuất ONNX.
    Tiền xử lý giống demo/ONNXRuntime/onnx_inference.py của YOLOX:
    letterbox về kích thước vào, pad 114, BGR, không chuẩn hoá."""

    def __init__(self, onnx_path: str | os.PathLike, backend: str = "auto", threads: int = 0):
        self.path = str(onnx_path)
        self.backend = None
        if backend in ("auto", "onnxruntime"):
            try:
                import onnxruntime as ort
                so = ort.SessionOptions()
                if threads:
                    so.intra_op_num_threads = threads
                self.sess = ort.InferenceSession(self.path, so, providers=["CPUExecutionProvider"])
                inp = self.sess.get_inputs()[0]
                self.in_name = inp.name
                self.size = (int(inp.shape[2]), int(inp.shape[3]))
                self.backend = "onnxruntime"
            except ImportError:
                if backend == "onnxruntime":
                    raise
        if self.backend is None:
            import cv2
            self.net = cv2.dnn.readNetFromONNX(self.path)
            s = 640 if "_s" in Path(self.path).stem or "_m" in Path(self.path).stem else 416
            self.size = (s, s)
            self.backend = "cv2.dnn"
        self._grids = self._make_grids()

    def _make_grids(self):
        H, W = self.size
        grids, strides = [], []
        for s in (8, 16, 32):
            hs, ws = H // s, W // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            g = np.stack((xv, yv), 2).reshape(-1, 2)
            grids.append(g)
            strides.append(np.full((g.shape[0], 1), s))
        return np.concatenate(grids, 0).astype(np.float32), np.concatenate(strides, 0).astype(np.float32)

    def _forward(self, img_bgr):
        import cv2
        H, W = self.size
        h0, w0 = img_bgr.shape[:2]
        r = min(H / h0, W / w0)
        nh, nw = int(round(h0 * r)), int(round(w0 * r))
        padded = np.full((H, W, 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)
        if self.backend == "onnxruntime":
            out = self.sess.run(None, {self.in_name: blob})[0][0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()[0]
        g, s = self._grids
        if out.shape[0] == g.shape[0] and out[:, 2:4].max() < 50:  # đầu ra chưa decode
            out = out.copy()
            out[:, :2] = (out[:, :2] + g) * s
            out[:, 2:4] = np.exp(out[:, 2:4]) * s
        return out, r

    def detect_person(self, img_bgr, conf_min=0.01, nms_iou=0.45, offset=(0, 0)):
        """Trả list [x1,y1,x2,y2,score] (toạ độ ảnh gốc) cho lớp người."""
        out, r = self._forward(img_bgr)
        scores = out[:, 4] * out[:, 5 + COCO_PERSON_ID]
        keep = scores >= conf_min
        if not keep.any():
            return []
        b = out[keep, :4]
        sc = scores[keep]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) / r
        h0, w0 = img_bgr.shape[:2]
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w0)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h0)
        keep = nms(xyxy, sc, nms_iou)
        ox, oy = offset
        return [[float(xyxy[i, 0] + ox), float(xyxy[i, 1] + oy), float(xyxy[i, 2] + ox),
                 float(xyxy[i, 3] + oy), float(sc[i])] for i in keep]

    def detect_tiled(self, img_bgr, grid=2, overlap=0.25, conf_min=0.01, nms_iou=0.5):
        """Suy luận theo ô (kiểu SAHI): chia ảnh thành grid×grid ô chồng nhau, mỗi ô
        được phóng to về kích thước vào của mô hình → người nhỏ thành người to hơn."""
        h0, w0 = img_bgr.shape[:2]
        tw = int(np.ceil(w0 / (grid - (grid - 1) * overlap)))
        th = int(np.ceil(h0 / (grid - (grid - 1) * overlap)))
        xs = np.linspace(0, max(0, w0 - tw), grid).astype(int)
        ys = np.linspace(0, max(0, h0 - th), grid).astype(int)
        dets = []
        for y in ys:
            for x in xs:
                tile = img_bgr[y:y + th, x:x + tw]
                dets += self.detect_person(tile, conf_min=conf_min, offset=(x, y))
        if not dets:
            return []
        arr = np.asarray(dets)
        keep = nms(arr[:, :4], arr[:, 4], nms_iou)
        return [dets[i] for i in keep]


def nms(boxes, scores, thr):
    boxes = np.asarray(boxes, float)
    order = np.argsort(-np.asarray(scores))
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        m = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][m < thr]
    return keep
