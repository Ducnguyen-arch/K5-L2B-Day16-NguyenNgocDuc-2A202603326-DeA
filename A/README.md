# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót

Tìm thêm ảnh chứa người nhỏ mà mô hình đã bỏ sót. So sánh cách tìm của nhóm với chọn ngẫu nhiên. Đây là bài làm theo nhóm.

## Nộp bài theo 4 bước

1. Sao chép cả thư mục mẫu của đề A. Giữ nguyên tên tệp và tiêu đề cột CSV.
2. Mở `submission.json`. Điền mã nhóm vào `group_id` và cấu hình thử nghiệm vào mục `protocol`. Giữ nguyên `schema` và `track`. Đổi `status` thành `completed` nếu đã hoàn thành, hoặc `partial` nếu nộp phần đã làm. Với bài chạy lỗi, ghi bước lỗi, log và hướng sửa trong báo cáo.
3. Điền `data_manifest.csv` và các bảng trong `evidence/` rồi lưu CSV dạng UTF-8. Hoàn thành phần **Khung báo cáo nộp bài** bên dưới.
4. Chuẩn bị một link repo hoặc notebook mà người chấm có quyền xem. Đặt README, JSON và CSV cùng bài nộp. Nếu dùng notebook, đính kèm hoặc liên kết tới các tệp minh chứng từ notebook. Xem thông báo của Lab Coach về kênh nộp, thời hạn và ai cần gửi link.

## Cách làm và ghi kết quả

- Trong `protocol.target_failure`, định nghĩa người nhỏ và thế nào là một ca bỏ sót. Nếu dùng mô hình phát hiện, ghi phiên bản, ngưỡng tin cậy và ngưỡng IoU (độ chồng giữa hai khung bao) dùng để xác minh.
- Chọn cùng `K` ảnh từ cùng kho ứng viên cho hai cách. Dùng chọn ngẫu nhiên làm đối chứng. Tách tập dùng để phát triển phương pháp khỏi kho ứng viên. Nếu giả lập kho chưa gán nhãn, chỉ mở nhãn sau khi đã chốt danh sách.
- Điền `evidence/selected.csv`. Đặt `method=baseline` cho chọn ngẫu nhiên và `method=proposed` cho cách của nhóm. Đánh `rank` từ 1 đến `K` riêng cho mỗi cách. `verified=true` khi ảnh có lỗi mục tiêu đã xác minh, `false` khi đã kiểm và ảnh không có lỗi đó.
- Báo tỷ lệ ảnh có lỗi mục tiêu cho từng cách và mức chênh theo điểm phần trăm. Nếu đối chứng bằng 0, chỉ báo chênh lệch. Minh họa ít nhất **3 ảnh** đúng hoặc sai bằng tư liệu được phép chia sẻ.

## Các cột dễ nhầm

| Trường | Cách điền |
| --- | --- |
| `group_id` | Trong `submission.json` là mã **nhóm học viên**. Trong `data_manifest.csv` là mã **cảnh, chuyến, phiên thu hoặc người tham gia** dùng để gom mẫu liên quan. Dùng `unknown` khi chưa xác định. |
| `sample_id`, `source_item_id` | `sample_id` là mã nhóm đặt để nối manifest với các bảng minh chứng. `source_item_id` là mã mẫu tại nguồn. |
| `role` | `train` = huấn luyện, `dev` = phát triển, `pool` = kho ứng viên hoặc nguồn đang phân tích, `test` = kiểm tra độc lập, `excluded` = loại khỏi thử nghiệm. Mẫu trong danh sách đã chọn phải thuộc `pool`. Tách các nhóm mẫu liên quan khi chúng thuộc những tập cần độc lập. |
| Quyền sử dụng | Ghi nguồn, URL, giấy phép hoặc điều khoản dùng, mục đích dùng, ngày và người kiểm quyền. `rights_status` dùng `allowed`, `review` hoặc `blocked`. `share_allowed` dùng `yes`, `no` hoặc `review`. Đưa mẫu chưa rõ quyền dùng vào `excluded`. Chỉ chia sẻ tư liệu gốc khi có quyền chia sẻ. |
| `seed`, `reference` | `seed` là số nguyên để có thể lặp lại lựa chọn ngẫu nhiên. Dùng `null` cho cách chạy tất định. `reference` ghi vị trí bằng chứng đã kiểm trong báo cáo hoặc tệp được phép chia sẻ. Các cờ trong CSV dùng `true` hoặc `false`. |

## Ví dụ điền mẫu

Các ID, số liệu và nguồn dưới đây là dữ liệu giả lập. Khi nộp, thay bằng dữ liệu của nhóm.

`submission.json`

```json
{
  "schema": "day16-codex-v1",
  "group_id": "NHOM-DEMO",
  "track": "A",
  "status": "completed",
  "protocol": {
    "pool": "kho-demo-v1",
    "evaluation_unit": "image",
    "baseline": {
      "name": "Lấy mẫu ngẫu nhiên",
      "seed": 16
    },
    "proposed": {
      "name": "Tìm ảnh tương tự",
      "seed": null
    },
    "split_rule": "Tách tập dev khỏi kho ứng viên theo cảnh.",
    "verification_rule": "Đối chiếu nhãn gốc và dự đoán sau khi khóa danh sách. Ngưỡng tin cậy 0,30 và IoU 0,50.",
    "k": 2,
    "target_failure": "Ảnh có ít nhất một người cao dưới 32 px mà detector bỏ sót."
  }
}
```

`data_manifest.csv` minh họa một dòng. Thêm một dòng cho mỗi mẫu dùng trong các bảng minh chứng.

```csv
sample_id,source_name,source_url,source_version,source_item_id,access_date,license_ref,rights_status,approved_use,rights_checked_on,rights_checked_by,share_allowed,transformations,checksum,role,group_id
img-01,DuLieuDemo,https://example.org/day16-demo,v1,goc-01,2026-11-29,Giay-phep-demo,allowed,lab,2026-11-29,Nguoi-kiem-demo,no,none,,pool,scene-01
```

`evidence/selected.csv`

```csv
method,rank,sample_id,verified,reference
baseline,1,img-02,false,README.md
baseline,2,img-03,false,README.md
proposed,1,img-01,true,README.md
proposed,2,img-02,false,README.md
```

Kết quả ví dụ: đối chứng 0/2, cách của nhóm 1/2, chênh lệch **+50 điểm phần trăm**.

## Khung báo cáo nộp bài

Báo cáo chi tiết: [A/REPORT.md](REPORT.md).

### Thông tin tóm tắt để nộp bài

- **Mô hình phát hiện (pretrained):** Torchvision ssdlite320_mobilenet_v3_large, trọng số COCO (SSDLite320_MobileNet_V3_Large_Weights.DEFAULT / file data/model.pth). Lớp person (label 1), SCORE_THR=0.5, IOU_THR=0.5, seed 42. Đây là mô hình **train sẵn**, dự án không huấn luyện lại detector.
- **Đối tượng lỗi:** GT bbox person có w*h < 32*32, bỏ iscrowd=1. Ảnh lỗi = có ít nhất 1 người nhỏ không khớp detection nào với IoU >= 0.5.
- **Dữ liệu:** COCO val2017 gồm 5.000 ảnh. Sau khi chạy detector và tính nhãn, tách theo cụm ảnh trùng lặp pHash (seed 42): dev = 1.250 ảnh (200 lỗi), pool = 3.750 ảnh (612 lỗi). Pool giấu nhãn trong image_table_public.csv.
- **Bảng ảnh có người (báo cáo):** 
esults/person_images.csv gồm 2.693 ảnh có >= 1 người GT, trong đó 814 ảnh có người nhỏ. Bảng này chỉ để thống kê, không dùng để chọn ảnh.
- **Phương pháp đề xuất:** trích 62 đặc trưng từ detections.json / detections_raw.json (đặc biệt là số box điểm thap 0.05-0.5 và box nho), cộng them do tuong dong embedding. Huan luyen Logistic Regression + Gradient Boosting tren dev; trong so hop nhat chon bang CV tren dev. Khong doc nhan pool.
- **Ket qua (K=100, seed 42):** baseline ngau nhien 8/100 = 8,0%; de xuat 90/100 = 90,0%; chenh +82 diem phan tram (gap 11,25 lan). AUC pool = 0,9088, AP = 0,6983; AUC dev = 0,879. Bang chứng: 
esults/evaluation.csv, 
esults/compare.png, 
esults/fig_*.png, A/evidence/selected.csv (200 dong), A/data_manifest.csv (12 dong).
- **Minh hoa:** 3 anh dung 488592, 74646, 406611; 3 anh sai 154087, 561958, 133244.
- **Quyen su dung:** COCO theo Terms of Use / CC BY 4.0 cho annotation; trong so PyTorch BSD-3-Clause; share_allowed=no cho anh goc.
- **Chay lai (khong can commit):** python scripts/select_duc_random.py --k 100; python scripts/select_duc_proposed.py --k 100; python scripts/evaluate.py --selections selections/duc_random_k100.csv selections/duc_proposed_k100.csv --k 100.
- **Giai thich 5 dong:** (1) Dev co nhan hoc dau vet loi cua detector, khong dung nhan pool; (2) dau vet manh nhat la nhieu box nguoi diem thap duoi 0,5 va box dien tich rat nho; (3) Logistic Regression + Gradient Boosting du doan xac suat anh loi tren dev; (4) cong do giong embedding giua pool va dev da biet loi; (5) trong so hop nhat chon bang CV tren dev, lay 100 anh diem cao nhat.
