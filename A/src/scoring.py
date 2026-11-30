"""Điểm ưu tiên (không dùng nhãn) cho cách đề xuất: "Phóng to để soi người nhỏ".

Ý tưởng (dựa trên SAHI, Akyon et al. 2022): người nhỏ mà mô hình bỏ sót khi chạy
cả ảnh thường lại được chính mô hình đó phát hiện khi ảnh được cắt ô và phóng to.
Vì vậy một ảnh đáng nghi khi:
  (a) lượt "zoom" tìm thấy người NHỎ mà lượt "base" (ở ngưỡng triển khai 0,30)
      không có khung nào trùng → bất đồng giữa hai lượt;
  (b) lượt base có khung người nhỏ nhưng điểm tin cậy dưới ngưỡng 0,30
      (gần như phát hiện được nhưng bị ngưỡng loại).

score = Σ_{z ∈ (a)} conf(z)  +  w_low · Σ_{b ∈ (b)} conf(b)

Tham số (zoom_conf, match_iou, size_factor, w_low, low_min) được chọn trên tập dev.
"""
from common import iou_matrix


def _small_like(b, cfg_target, size_factor):
    w, h = b[2] - b[0], b[3] - b[1]
    s = cfg_target["small_px"] * size_factor
    if cfg_target["small_rule"] == "area":
        return w * h < s * s
    return h < s


def image_score(pred: dict, cfg_target: dict, p: dict) -> tuple[float, dict]:
    deploy = [b for b in pred["base"] if b[4] >= cfg_target["conf_thr"]]
    zoom_small = [z for z in pred["zoom"] if z[4] >= p["zoom_conf"] and _small_like(z, cfg_target, p["size_factor"])]
    if zoom_small and deploy:
        M = iou_matrix([z[:4] for z in zoom_small], [b[:4] for b in deploy])
        unmatched = [z for z, row in zip(zoom_small, M) if row.max() < p["match_iou"]]
    else:
        unmatched = zoom_small
    low = [b for b in pred["base"] if p["low_min"] <= b[4] < cfg_target["conf_thr"]
           and _small_like(b, cfg_target, p["size_factor"])]
    s_zoom = sum(z[4] for z in unmatched)
    s_low = sum(b[4] for b in low)
    return s_zoom + p["w_low"] * s_low, {"zoom_unmatched": unmatched, "base_low": low,
                                          "s_zoom": s_zoom, "s_low": s_low}


DEFAULT_PARAMS = {"zoom_conf": 0.3, "match_iou": 0.3, "size_factor": 1.5, "w_low": 0.5, "low_min": 0.05}

GRID = {
    "zoom_conf": [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 1.01],  # 1.01 = tắt lượt zoom
    "match_iou": [0.1, 0.3, 0.5],
    "size_factor": [1.0, 1.5, 2.0],
    "w_low": [0.0, 0.25, 0.5, 1.0],
    "low_min": [0.05, 0.10],
}
