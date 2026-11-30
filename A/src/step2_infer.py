"""Bước 2 · Chạy detector trên dev + pool (KHÔNG đọc nhãn).

Với mỗi ảnh lưu hai bộ dự đoán lớp người (conf ≥ 0.01, sau NMS):
  base : mô hình mục tiêu chạy trên cả ảnh — đây là "mô hình đang bỏ sót"
  zoom : cùng/khác mô hình chạy theo ô 2×2 chồng 25% (mỗi ô phóng về 416×416)
Kết quả: work/preds.jsonl (có thể chạy tiếp nếu bị ngắt).

Chạy:  python src/step2_infer.py [--config config.json] [--roles dev,pool]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from common import LAB_ROOT, YoloxDetector, lab_path, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--roles", default="dev,pool")
    ap.add_argument("--max-seconds", type=float, default=0, help="dừng sau N giây (chạy tiếp lần sau)")
    ap.add_argument("--backend", default="auto", choices=["auto", "onnxruntime", "cv2"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    work = lab_path(cfg["work_dir"])
    recs = json.loads((work / "samples.json").read_text(encoding="utf-8"))
    roles = set(args.roles.split(","))
    todo = [r for r in recs if r["role"] in roles]

    out_path = work / "preds.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["sample_id"])
    todo = [r for r in todo if r["sample_id"] not in done]
    print(f"Cần suy luận {len(todo)} ảnh (đã có {len(done)})")

    m = cfg["models"]
    target = YoloxDetector(lab_path(m["target"]), backend=args.backend)
    zoom = target if m["zoom"] == m["target"] else YoloxDetector(lab_path(m["zoom"]), backend=args.backend)
    print(f"Backend: {target.backend}; target={m['target']} zoom={m['zoom']} grid={m['zoom_grid']}")

    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            p = Path(r["path"]);  p = p if p.is_absolute() else LAB_ROOT / p
            img = cv2.imread(str(p))
            if img is None:
                print("Bỏ qua ảnh lỗi", p); continue
            base = target.detect_person(img, conf_min=0.01)
            zm = zoom.detect_tiled(img, grid=m["zoom_grid"], overlap=m["zoom_overlap"], conf_min=0.01)
            rnd = lambda L: [[round(v, 2) for v in b[:4]] + [round(b[4], 4)] for b in L]
            f.write(json.dumps({"sample_id": r["sample_id"], "base": rnd(base), "zoom": rnd(zm)}) + "\n")
            if args.max_seconds and time.time() - t0 > args.max_seconds:
                print(f"  dừng tạm sau {i} ảnh (còn {len(todo) - i})"); break
            if i % 100 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el:.0f}s  ({el / i * 1000:.0f} ms/ảnh)", flush=True)


if __name__ == "__main__":
    main()
