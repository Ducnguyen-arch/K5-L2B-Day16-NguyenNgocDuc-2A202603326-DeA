## Khung báo cáo nộp bài (đã điền)

### Vấn đề và nghiên cứu

Đề bài hỏi: làm thế nào tìm được ảnh có lỗi "bỏ sót người nhỏ" trong kho chưa gán nhãn. Giả thuyết: lỗi này để lại dấu vết trong hành vi của detector, cụ thể là nhiều khung `person` điểm thấp (0,05–0,5) và nhiều khung có diện tích rất nhỏ; ảnh có những dấu vết đó thì khả năng có người nhỏ bị bỏ sót cao hơn ngẫu nhiên. Tài liệu tham khảo: torchvision SSDlite320 MobileNetV3 (`SSDLite320_MobileNet_V3_Large_Weights`) và COCO val2017 (`https://cocodataset.org`). Ta dùng dev có nhãn để học dấu vết đó, rồi xếp hạng pool mà không mở nhãn pool.

### Dữ liệu và quyền sử dụng

Dùng COCO val2017: 5.000 ảnh, nhãn `instances_val2017.json`. Sau khi chạy detector và tính nhãn `is_error`, tách thành dev = 1.250 ảnh (200 lỗi, 16%) và pool = 3.750 ảnh (612 lỗi, 16,32%) theo cụm ảnh trùng lặp pHash (seed 42) để tránh rò rỉ giữa dev và pool. Nhãn pool bị xóa khỏi `image_table_public.csv`; chỉ `evaluate.py`/`visualize.py` đọc `ground_truth.csv` sau khi đã chốt danh sách. Quyền: COCO theo Terms of Use/CC BY 4.0 cho phần chú thích; trọng số SSDlite theo BSD-3-Clause của PyTorch. Ảnh gốc có `share_allowed=no`, chỉ dùng trong bài nộp nội bộ lớp (xem `data_manifest.csv`).

### Cài đặt và chạy lại

Python 3.10; torch 2.14.1+cpu, torchvision 0.29.2+cpu, pycocotools, pandas, numpy, pillow, scikit-learn, matplotlib, imagehash. Ngưỡng cố định: `SCORE_THR=0,5`, `IOU_THR=0,5`, `w*h<32*32`, bỏ `iscrowd=1`, seed 42. Lệnh chạy từ thư mục repo:

```bash
python scripts/select_duc_random.py   --k 100   # -> selections/duc_random_k100.csv
python scripts/select_duc_proposed.py --k 100   # -> selections/duc_proposed_k100.csv
python scripts/evaluate.py --selections selections/duc_random_k100.csv selections/duc_proposed_k100.csv --k 100
python scripts/visualize.py --compare selections/duc_random_k100.csv selections/duc_proposed_k100.csv --out results/compare.png
```

### Đối chứng và kết quả

Cùng kho pool 3.750 ảnh, cùng K=100, seed 42. Đối chứng là chọn ngẫu nhiên không thay thế. Kết quả (`results/evaluation.csv`, `results/compare.png`, chi tiết 200 dòng trong `evidence/selected.csv`):

| Phương pháp | K | Số ảnh lỗi | Tỉ lệ | Chênh vs random |
| --- | --- | --- | --- | --- |
| Baseline (ngẫu nhiên) | 100 | 8/100 | 8,0% | — |
| Đề xuất (detector-behavior + embedding) | 100 | 90/100 | 90,0% | +82 điểm phần trăm |

Phương pháp đề xuất tìm được nhiều ảnh lỗi gấp 11,25 lần so với chọn ngẫu nhiên. AUC trên toàn pool của score đề xuất là 0,9088, AP = 0,6983 (tính từ `results/proposed_all_pool_scores.csv`), AUC nội bộ trên dev = 0,879. Minh hoạ (3 ca đúng): `results/fig_488592.png` (6 người nhỏ sót), `results/fig_74646.png` (10), `results/fig_406611.png` (10). Minh hoạ (3 ca sai): `results/fig_154087.png`, `results/fig_561958.png`, `results/fig_133244.png` (đều 0 người nhỏ sót).

### Phân tích lỗi và bước tiếp theo

Ca sai ví dụ image_id=154087: detector trả về nhiều khung điểm thấp nên mô hình xếp hạng cao, nhưng thực tế các khung đó là người lớn bị che khuất hoặc vật thể giống người, không phải người nhỏ bị sót. Hạn chế khác: SSDlite320 có input 320px nên nhiễu với ảnh đông người; embedding ResNet18 không được huấn luyện riêng cho lỗi này; phát hiện lỗi phụ thuộc vào chính detector đã dùng để tạo nhãn. Bước tiếp theo: dùng backbone/embedding chuyên biệt hơn (CLIP hoặc detector lớn hơn), thêm nhãn "vùng nghi ngờ" do người dùng gán, và kiểm tra lại với detector khác để tránh thiên vị.

### Demo và đóng góp

(2A202603326,2A202604065,2A202603246,2A202603233,2A202603343): xây dựng pipeline dữ liệu dùng chung (SSDlite + embedding + tách dev/pool), baseline ngẫu nhiên, phương pháp đề xuất, script đánh giá và minh hoạ; giải thích được ca sai ở trên bằng cách mở `results/fig_154087.png` và chỉ ra khung điểm thấp không phải người nhỏ. Các thành viên khác đảm nhận embedding/heuristic/evaluate/visualize theo bản chia việc. Bước demo: chạy 4 lệnh ở mục "Cài đặt và chạy lại", xem bảng `results/evaluation.csv` và 6 ảnh minh hoạ.

### Giải thích 5 dòng về phương pháp (bắt buộc)

1. Tôi dùng dev có nhãn để học dấu vết của lỗi trong kết quả detector, không dùng nhãn pool.
2. Dấu vết quan trọng nhất là nhiều khung người điểm thấp dưới 0,5 và khung có diện tích rất nhỏ.
3. Tôi huấn luyện Logistic Regression và Gradient Boosting trên dev để đoán xác suất ảnh có lỗi.
4. Tôi cộng thêm độ giống embedding giữa ảnh pool và các ảnh dev đã biết là có lỗi.
5. Trọng số hợp nhất chọn bằng cross-validation trên dev, rồi lấy 100 ảnh pool có điểm cao nhất.
