"""Bước 4 · Chọn K ảnh từ POOL cho hai cách và KHOÁ danh sách (KHÔNG đọc nhãn).

  baseline : random.Random(seed).sample(pool đã sắp theo sample_id, K)
  proposed : K ảnh có điểm ưu tiên cao nhất (tham số đã chốt ở bước 3), hoà điểm
             thì xếp theo sample_id → tất định (seed = null)

Ghi work/locked_selection.json kèm SHA-256 của danh sách và thời điểm khoá.
Bước 5 từ chối chạy nếu danh sách bị sửa sau khi khoá.

Chạy:  python src/step4_select.py [--config config.json]
"""
import argparse
import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import lab_path, load_config  # noqa: E402
from scoring import image_score  # noqa: E402


def selection_hash(sel: dict) -> str:
    core = {"baseline": sel["baseline"], "proposed": sel["proposed"], "k": sel["k"], "seed": sel["seed"],
            "params": sel["params"]}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--force", action="store_true", help="ghi đè danh sách đã khoá (KHÔNG nên)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    work = lab_path(cfg["work_dir"])
    lock = work / "locked_selection.json"
    if lock.exists() and not args.force:
        sys.exit("Danh sách đã khoá. Dùng --force nếu thật sự muốn chọn lại (phải ghi lý do vào báo cáo).")

    recs = json.loads((work / "samples.json").read_text(encoding="utf-8"))
    pool_ids = sorted(r["sample_id"] for r in recs if r["role"] == "pool")
    preds = {}
    for line in (work / "preds.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line); preds[d["sample_id"]] = d
    missing = [i for i in pool_ids if i not in preds]
    if missing:
        sys.exit(f"Thiếu dự đoán cho {len(missing)} ảnh pool — chạy lại bước 2")
    params = json.loads((work / "tuned_params.json").read_text(encoding="utf-8"))["params"]
    K, seed = cfg["k"], cfg["baseline_seed"]
    if K > len(pool_ids):
        sys.exit(f"K={K} lớn hơn pool ({len(pool_ids)})")

    baseline = random.Random(seed).sample(pool_ids, K)
    scored = []
    for i in pool_ids:
        s, info = image_score(preds[i], cfg["target"], params)
        scored.append((s, i, len(info["zoom_unmatched"]), len(info["base_low"])))
    scored.sort(key=lambda t: (-t[0], t[1]))
    proposed = [t[1] for t in scored[:K]]
    n_pos_score = sum(1 for t in scored if t[0] > 0)

    sel = {"k": K, "seed": seed, "params": params, "baseline": baseline, "proposed": proposed,
           "proposed_scores": {t[1]: round(t[0], 4) for t in scored[:K]},
           "pool_size": len(pool_ids), "pool_images_with_positive_score": n_pos_score,
           "locked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "labels_read_before_lock": False}
    sel["sha256"] = selection_hash(sel)
    lock.write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
    (work / "pool_scores.json").write_text(json.dumps({t[1]: round(t[0], 4) for t in scored}), encoding="utf-8")
    print(f"Pool {len(pool_ids)} ảnh; {n_pos_score} ảnh có điểm > 0. Đã khoá K={K} cho mỗi cách.")
    print("SHA-256 danh sách:", sel["sha256"])
    print("Trùng nhau giữa hai danh sách:", len(set(baseline) & set(proposed)))


if __name__ == "__main__":
    main()
