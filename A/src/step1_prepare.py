"""Bước 1 · Lập manifest và chia tập (KHÔNG đọc nhãn).

- Gán role: dev (phát triển phương pháp) / pool (kho ứng viên) / excluded.
- Chia theo group_id (ảnh gốc trước tăng cường của Roboflow): nhóm nào đã có mặt
  trong dev thì mọi bản của nó trong pool bị chuyển sang excluded → dev và pool độc lập.
- Ghi data_manifest.csv (đúng tiêu đề cột của đề) + work/samples.json.

Chạy:  python src/step1_prepare.py [--config config.json]
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import LAB_ROOT, lab_path, load_config, load_dataset, sample_id_for, sha256_file, write_csv  # noqa: E402

MANIFEST_COLS = ["sample_id", "source_name", "source_url", "source_version", "source_item_id", "access_date",
                 "license_ref", "rights_status", "approved_use", "rights_checked_on", "rights_checked_by",
                 "share_allowed", "transformations", "checksum", "role", "group_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = cfg["dataset"]
    work = lab_path(cfg["work_dir"]); work.mkdir(parents=True, exist_ok=True)

    samples = load_dataset(lab_path(ds["root"]), ds.get("person_class_ids"), with_labels=False)
    splits = sorted({s.split for s in samples})
    print(f"Đọc {len(samples)} ảnh, các split nguồn: {splits}")

    # --- gán dev / pool theo split nguồn, hoặc theo hash nhóm nếu chỉ có 1 split ---
    dev_splits = set(ds["dev_splits"]) & set(splits)
    pool_splits = set(ds["pool_splits"]) & set(splits)
    if not dev_splits or not pool_splits:
        frac = ds["dev_fraction_if_single_split"]
        print(f"Không đủ split dev/pool riêng → chia theo hash group_id, dev = {frac:.0%}")
        def role_of(s):
            h = int(hashlib.md5(s.group_id.encode()).hexdigest(), 16) % 1000
            return "dev" if h < frac * 1000 else "pool"
    else:
        def role_of(s):
            return "dev" if s.split in dev_splits else ("pool" if s.split in pool_splits else "excluded")

    roles = {id(s): role_of(s) for s in samples}
    dev_groups = {s.group_id for s in samples if roles[id(s)] == "dev"}
    n_leak = 0
    for s in samples:
        if roles[id(s)] == "pool" and s.group_id in dev_groups:
            roles[id(s)] = "excluded"; n_leak += 1
    print(f"Chuyển {n_leak} ảnh pool sang excluded vì cùng nhóm (ảnh gốc) với dev")

    # --- quyền sử dụng: chưa rõ quyền → excluded ---
    rights_ok = ds["rights_status"] == "allowed" and "CAN_DIEN" not in ds["license_ref"]
    if not rights_ok:
        print("CẢNH BÁO: license_ref/rights_status chưa xác nhận → coi như 'review'. "
              "Điền dataset.license_ref trong config.json rồi chạy lại.")

    # --- giới hạn kích thước pool (lấy mẫu ngẫu nhiên có seed, theo nhóm) ---
    pool = [s for s in samples if roles[id(s)] == "pool"]
    if ds.get("pool_max") and len(pool) > ds["pool_max"]:
        groups = sorted({s.group_id for s in pool})
        rng = random.Random(ds["pool_seed"])
        rng.shuffle(groups)
        keep, n = set(), 0
        by_g = {}
        for s in pool:
            by_g.setdefault(s.group_id, []).append(s)
        for g in groups:
            if n >= ds["pool_max"]:
                break
            keep.add(g); n += len(by_g[g])
        for s in pool:
            if s.group_id not in keep:
                roles[id(s)] = "excluded"
        print(f"Pool lớn hơn pool_max={ds['pool_max']} → giữ {n} ảnh (seed {ds['pool_seed']}), phần còn lại excluded")

    rows, recs = [], []
    seen = set()
    for s in samples:
        sid = sample_id_for(s)
        assert sid not in seen, sid
        seen.add(sid)
        role = roles[id(s)]
        if not rights_ok and role != "excluded":
            rights_status, share = "review", "review"
        else:
            rights_status, share = ds["rights_status"], ds["share_allowed"]
        rows.append({
            "sample_id": sid, "source_name": ds["name"], "source_url": ds["url"],
            "source_version": ds["version"], "source_item_id": f"{s.split}/{s.source_item_id}",
            "access_date": ds["access_date"], "license_ref": ds["license_ref"], "rights_status": rights_status,
            "approved_use": ds["approved_use"], "rights_checked_on": ds["rights_checked_on"],
            "rights_checked_by": ds["rights_checked_by"], "share_allowed": share,
            "transformations": ("Roboflow: auto-orient + resize 512x512 (stretch); tăng cường chỉ áp cho train" if s.split != "train" else "Roboflow: auto-orient + resize 512x512 + tăng cường x5") + "; nhóm không chỉnh sửa thêm",
            "checksum": "sha256:" + sha256_file(s.image_path), "role": role, "group_id": s.group_id or "unknown",
        })
        recs.append({"sample_id": sid, "split": s.split, "role": role, "group_id": s.group_id,
                     "path": str(s.image_path.relative_to(LAB_ROOT)) if s.image_path.is_relative_to(LAB_ROOT) else str(s.image_path),
                     "source_item_id": s.source_item_id, "width": s.width, "height": s.height})

    write_csv(LAB_ROOT / "data_manifest.csv", rows, MANIFEST_COLS)
    (work / "samples.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    cnt = {}
    for r in recs:
        cnt[r["role"]] = cnt.get(r["role"], 0) + 1
    n_groups = {r: len({x["group_id"] for x in recs if x["role"] == r}) for r in cnt}
    print("Số ảnh theo role:", cnt, "| số nhóm (ảnh gốc):", n_groups)
    (work / "split_summary.json").write_text(json.dumps({"images": cnt, "groups": n_groups, "moved_for_leak": n_leak},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
