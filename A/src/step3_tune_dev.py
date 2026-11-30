"""Bước 3 · Phát triển phương pháp trên tập DEV (được phép đọc nhãn dev).

- Tính lỗi mục tiêu cho từng ảnh dev (người nhỏ bị bỏ sót).
- Dò lưới tham số của điểm ưu tiên, chọn bộ có Average Precision (AP) xếp hạng cao
  nhất trên dev; báo thêm Precision@K_dev.
- So sánh các biến thể (chỉ zoom, chỉ điểm thấp) để biết thành phần nào có ích.
Kết quả: work/tuned_params.json, evidence/dev_tuning.csv, evidence/dev_ablation.csv

Chạy:  python src/step3_tune_dev.py [--config config.json]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import lab_path, load_config, load_dataset, sample_id_for, target_failure, write_csv  # noqa: E402
from scoring import GRID, image_score  # noqa: E402


def average_precision(scores, labels):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    tp, ap, npos = 0, 0.0, sum(labels)
    for r, i in enumerate(order, 1):
        if labels[i]:
            tp += 1
            ap += tp / r
    return ap / npos if npos else 0.0


def precision_at(scores, labels, k):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return sum(labels[i] for i in order) / max(1, len(order))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    work, evd = lab_path(cfg["work_dir"]), lab_path(cfg["evidence_dir"])
    recs = {r["sample_id"]: r for r in json.loads((work / "samples.json").read_text(encoding="utf-8"))}
    dev_ids = {sid for sid, r in recs.items() if r["role"] == "dev"}
    n_pool = sum(1 for r in recs.values() if r["role"] == "pool")
    preds = {}
    for line in (work / "preds.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line); preds[d["sample_id"]] = d

    # nhãn: chỉ cho ảnh dev
    samples = load_dataset(lab_path(cfg["dataset"]["root"]), cfg["dataset"].get("person_class_ids"), with_labels=True)
    gt = {sample_id_for(s): s.gt_boxes for s in samples if sample_id_for(s) in dev_ids}
    ids = sorted(i for i in dev_ids if i in preds)
    labels = [int(target_failure(gt[i], preds[i]["base"], cfg)["failure"]) for i in ids]
    base_rate = sum(labels) / len(labels)
    k_dev = max(10, round(cfg["k"] * len(ids) / max(1, n_pool)))
    print(f"Dev: {len(ids)} ảnh, {sum(labels)} ảnh có lỗi mục tiêu (tỷ lệ nền {base_rate:.1%}); K_dev={k_dev}")

    keys = list(GRID)
    rows = []
    for combo in itertools.product(*[GRID[k] for k in keys]):
        p = dict(zip(keys, combo))
        if p["w_low"] == 0 and p["low_min"] != GRID["low_min"][0]:
            continue  # trùng lặp
        sc = [image_score(preds[i], cfg["target"], p)[0] for i in ids]
        rows.append({**p, "AP": round(average_precision(sc, labels), 4),
                     "P_at_Kdev": round(precision_at(sc, labels, k_dev), 4)})
    rows.sort(key=lambda r: (-r["AP"], -r["P_at_Kdev"]))
    best = {k: rows[0][k] for k in keys}
    write_csv(evd / "dev_tuning.csv", rows, keys + ["AP", "P_at_Kdev"])
    print("Top-5 bộ tham số trên dev:")
    for r in rows[:5]:
        print("  ", r)

    # biến thể để phân tích
    variants = {
        "proposed (zoom + low-conf)": best,
        "chỉ zoom (w_low=0)": {**best, "w_low": 0.0},
        "chỉ điểm thấp (tắt zoom)": {**best, "zoom_conf": 1.01, "w_low": 1.0},
    }
    abl = [{"variant": "ngẫu nhiên (kỳ vọng)", "AP": round(base_rate, 4), "P_at_Kdev": round(base_rate, 4)}]
    for name, p in variants.items():
        sc = [image_score(preds[i], cfg["target"], p)[0] for i in ids]
        abl.append({"variant": name, "AP": round(average_precision(sc, labels), 4),
                    "P_at_Kdev": round(precision_at(sc, labels, k_dev), 4)})
    write_csv(evd / "dev_ablation.csv", abl, ["variant", "AP", "P_at_Kdev"])
    for a in abl:
        print("  ", a)

    out = {"params": best, "dev_images": len(ids), "dev_failures": sum(labels), "dev_base_rate": base_rate,
           "k_dev": k_dev, "dev_AP": rows[0]["AP"], "dev_P_at_Kdev": rows[0]["P_at_Kdev"],
           "n_combos": len(rows)}
    (work / "tuned_params.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Đã lưu work/tuned_params.json:", best)


if __name__ == "__main__":
    main()
