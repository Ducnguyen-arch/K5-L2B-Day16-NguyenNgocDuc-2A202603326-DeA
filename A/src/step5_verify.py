"""Bước 5 · Mở nhãn SAU KHI khoá danh sách, xác minh và báo kết quả.

- Kiểm SHA-256 của danh sách đã khoá.
- verified=true khi ảnh có ≥1 người nhỏ (nhãn gốc) bị mô hình mục tiêu bỏ sót
  (không có dự đoán conf ≥ 0,30 ghép được với IoU ≥ 0,50).
- Ghi evidence/selected.csv, evidence/verification_details.csv, evidence/results.json,
  evidence/results.md và ≥3 ảnh minh hoạ trong evidence/figures/.

Chạy:  python src/step5_verify.py [--config config.json]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import LAB_ROOT, lab_path, load_config, load_dataset, read_csv, sample_id_for, target_failure, write_csv  # noqa: E402
from scoring import image_score  # noqa: E402
from step4_select import selection_hash  # noqa: E402


def wilson(x, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_two_sided(a, b, c, d):
    """Bảng 2×2 [[a,b],[c,d]] — kiểm định chính xác Fisher hai phía."""
    n1, n2, m = a + b, c + d, a + c
    N = n1 + n2
    def pmf(x):
        return math.comb(n1, x) * math.comb(n2, m - x) / math.comb(N, m)
    p0 = pmf(a)
    lo, hi = max(0, m - n2), min(n1, m)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p0 * (1 + 1e-9)))


COL = {"miss": (0, 0, 255), "hit": (0, 200, 0), "other": (170, 170, 170), "det": (255, 120, 0), "zoom": (0, 220, 255)}


def draw_example(img, gt, fail, preds, info, cfg, title):
    t = cfg["target"]
    vis = img.copy()
    for b in [p for p in preds["base"] if p[4] >= t["conf_thr"]]:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL["det"], 1)
    for z in info["zoom_unmatched"]:
        cv2.rectangle(vis, (int(z[0]) - 2, int(z[1]) - 2), (int(z[2]) + 2, int(z[3]) + 2), COL["zoom"], 1)
    for i, b in enumerate(gt):
        c = COL["miss"] if i in fail["missed_idx"] else (COL["hit"] if i in fail["small_idx"] else COL["other"])
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, 2 if c != COL["other"] else 1)
    # khung phóng to quanh người nhỏ bị bỏ sót (hoặc ứng viên zoom nếu không có)
    focus = [gt[i] for i in fail["missed_idx"]] or [z[:4] for z in info["zoom_unmatched"]] or [gt[i] for i in fail["small_idx"]]
    H, W = vis.shape[:2]
    scale = 720 / H
    main = cv2.resize(vis, (int(W * scale), 720))
    crops = []
    for b in focus[:3]:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        half = max(24, 1.5 * max(b[2] - b[0], b[3] - b[1]))
        x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
        x2, y2 = int(min(W, cx + half)), int(min(H, cy + half))
        crop = vis[y1:y2, x1:x2]
        if crop.size:
            crops.append(cv2.resize(crop, (240, 240), interpolation=cv2.INTER_NEAREST))
    panel = np.full((720, 240, 3), 255, np.uint8)
    for j, c in enumerate(crops):
        panel[j * 240:(j + 1) * 240] = c
    out = np.hstack([main, panel])
    bar = np.full((60, out.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(bar, "red=small GT missed  green=small GT found  gray=other GT  blue=pred conf>=0.30  yellow=zoom-only cand.",
                (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    return np.vstack([bar, out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    work, evd = lab_path(cfg["work_dir"]), lab_path(cfg["evidence_dir"])
    sel = json.loads((work / "locked_selection.json").read_text(encoding="utf-8"))
    if selection_hash(sel) != sel["sha256"]:
        sys.exit("Danh sách đã khoá bị thay đổi sau khi khoá — dừng.")
    recs = {r["sample_id"]: r for r in json.loads((work / "samples.json").read_text(encoding="utf-8"))}
    preds = {}
    for line in (work / "preds.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line); preds[d["sample_id"]] = d
    manifest = {r["sample_id"]: r for r in read_csv(LAB_ROOT / "data_manifest.csv")}

    # ---- MỞ NHÃN (sau khi khoá) ----
    samples = load_dataset(lab_path(cfg["dataset"]["root"]), cfg["dataset"].get("person_class_ids"), with_labels=True)
    by_id = {sample_id_for(s): s for s in samples}
    pool_ids = [i for i, r in recs.items() if r["role"] == "pool"]
    params = sel["params"]

    def check(i):
        s = by_id[i]
        f = target_failure(s.gt_boxes, preds[i]["base"], cfg)
        sc, info = image_score(preds[i], cfg["target"], params)
        return s, f, sc, info

    # tỷ lệ nền của toàn pool (chỉ để đối chiếu, tính sau khi khoá)
    pool_fail = sum(check(i)[1]["failure"] for i in pool_ids)

    try:
        det_ref = (evd / "verification_details.csv").relative_to(LAB_ROOT).as_posix()
    except ValueError:
        det_ref = str(evd / "verification_details.csv")
    rows, details, res = [], [], {}
    cache = {}
    for method in ("baseline", "proposed"):
        hits = 0
        for rank, i in enumerate(sel[method], 1):
            s, f, sc, info = cache.setdefault(i, check(i))
            hits += f["failure"]
            rows.append({"method": method, "rank": rank, "sample_id": i, "verified": "true" if f["failure"] else "false",
                         "reference": det_ref})
            details.append({"method": method, "rank": rank, "sample_id": i, "source_item_id": recs[i]["source_item_id"],
                            "image_w": s.width, "image_h": s.height, "n_person_gt": f["n_person"],
                            "n_small_gt": f["n_small"], "n_small_missed": f["n_small_missed"],
                            "verified": "true" if f["failure"] else "false", "priority_score": round(sc, 4),
                            "n_zoom_only_small": len(info["zoom_unmatched"]), "n_low_conf_small": len(info["base_low"])})
        K = len(sel[method])
        lo, hi = wilson(hits, K)
        res[method] = {"hits": hits, "k": K, "rate": hits / K, "wilson95": [round(lo, 4), round(hi, 4)]}

    b, p = res["baseline"], res["proposed"]
    res["diff_pp"] = round(100 * (p["rate"] - b["rate"]), 1)
    res["fisher_p_two_sided"] = fisher_two_sided(p["hits"], p["k"] - p["hits"], b["hits"], b["k"] - b["hits"])
    res["pool"] = {"size": len(pool_ids), "failures": pool_fail, "rate": pool_fail / len(pool_ids)}
    res["lift_vs_baseline"] = (p["rate"] / b["rate"]) if b["rate"] > 0 else None
    res["sha256"] = sel["sha256"]; res["locked_at"] = sel["locked_at"]; res["params"] = params

    # ---- ảnh minh hoạ: ≥3 ảnh (đúng + sai), chỉ ảnh share_allowed=yes ----
    figdir = evd / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    picks = []
    prop = [d for d in details if d["method"] == "proposed"]
    base = [d for d in details if d["method"] == "baseline"]
    picks += [("proposed", "TRUE", d) for d in [d for d in prop if d["verified"] == "true"][:2]]
    picks += [("proposed", "FALSE", d) for d in [d for d in prop if d["verified"] == "false"][:1]]
    bt = [d for d in base if d["verified"] == "true" and d["sample_id"] not in {x[2]["sample_id"] for x in picks}]
    bf = [d for d in base if d["verified"] == "false"]
    picks += [("baseline", "TRUE", bt[0])] if bt else []
    picks += [("baseline", "FALSE", bf[0])] if bf else []
    figs = {}
    for method, verdict, d in picks:
        i = d["sample_id"]
        if manifest.get(i, {}).get("share_allowed") != "yes":
            continue
        s, f, sc, info = cache[i]
        img = cv2.imread(str(s.image_path))
        title = (f"{method} rank {d['rank']} | {i} | verified={verdict.lower()} | small GT {f['n_small']}, "
                 f"missed {f['n_small_missed']} | score {sc:.2f}")
        path = figdir / f"{method}_rank{d['rank']:02d}_{verdict.lower()}_{i}.jpg"
        cv2.imwrite(str(path), draw_example(img, s.gt_boxes, f, preds[i], info, cfg, title), [cv2.IMWRITE_JPEG_QUALITY, 88])
        figs[(method, d["rank"])] = path.relative_to(LAB_ROOT).as_posix()
    for r in rows:
        if (r["method"], r["rank"]) in figs:
            r["reference"] = figs[(r["method"], r["rank"])]
    res["figures"] = sorted(figs.values())

    write_csv(evd / "selected.csv", rows, ["method", "rank", "sample_id", "verified", "reference"])
    write_csv(evd / "verification_details.csv", details, list(details[0].keys()))
    (evd / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    md = [
        "# Kết quả Day 16 · Đề A",
        "",
        f"Danh sách khoá lúc {sel['locked_at']} (SHA-256 `{sel['sha256'][:16]}…`), nhãn chỉ được mở sau đó.",
        "",
        "| Cách | Ảnh có lỗi mục tiêu / K | Tỷ lệ | KTC 95% (Wilson) |",
        "| --- | --- | --- | --- |",
        f"| baseline (ngẫu nhiên, seed {sel['seed']}) | {b['hits']}/{b['k']} | {b['rate']:.1%} | {b['wilson95'][0]:.1%}–{b['wilson95'][1]:.1%} |",
        f"| proposed (phóng to soi người nhỏ) | {p['hits']}/{p['k']} | {p['rate']:.1%} | {p['wilson95'][0]:.1%}–{p['wilson95'][1]:.1%} |",
        "",
        f"Chênh lệch: **{res['diff_pp']:+.1f} điểm phần trăm** (Fisher hai phía p = {res['fisher_p_two_sided']:.2g}).",
        f"Tỷ lệ nền của cả pool (tính sau khi khoá): {pool_fail}/{len(pool_ids)} = {res['pool']['rate']:.1%}.",
    ]
    (evd / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("Ảnh minh hoạ:", *res["figures"], sep="\n  ")


if __name__ == "__main__":
    main()
