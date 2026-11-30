- Phút 0–15: Chốt đề cương (cả nhóm)
Chốt định nghĩa và ghi vào đề cương 1 trang:
Người nhỏ: bbox GT có w×h < 32×32, bỏ vùng crowd.
Ảnh lỗi: có ít nhất một người nhỏ mà SSDlite bỏ sót (score ≥ 0.5, IoU < 0.5).
Giả thuyết: ảnh chọn bằng embedding/heuristic chứa lỗi nhiều hơn random.
Chỉ số: Precision@K (K = 100) và lift so với random.
Mỗi người copy bối cảnh chung + prompt riêng cho AI Agent.

- Phút 15–35: Tải dữ liệu và kiểm quyền
Cả 5 người tải COCO val2017 về data/ (ảnh và instances_val2017.json), thêm data/ vào .gitignore.
Người 5 xác minh giấy phép và viết SOURCES.md.

- Phút 35–50: Tạo bảng dùng chung (Người 1)
Chạy step1_build_table.py: lọc ảnh có người, chạy SSDlite, đánh dấu is_error, chia dev 500 / pool còn lại (seed 42).
Kiểm tra tỉ lệ is_error ở pool (nên 5–30%) và xem detections.json có box điểm thấp không (nếu không, chạy lại với box_score_thresh=0.05).
Chạy split_labels.py để tách image_table_public.csv (pool không có nhãn) và ground_truth.csv.
Commit và push: script, 2 file CSV, detections.json. Các bạn khác git pull.

- Phút 35–75: Làm song song
Người	Việc
1	Sau khi push CSV, hỗ trợ debug và chạy thêm seed
2	embed.py, select_embedding.py (hai chế độ centroid và max)
3	select_heuristics.py (confidence, size, combo)
4	evaluate.py: Precision@K, lift, random 50 seed, p-value
5	visualize.py, khung REPORT.md

Người 1: hỗ trợ debug và chạy thêm seed

Sau khi push CSV, Người 1 không còn việc chính nên làm hai việc:

Debug: khi ai đó báo lỗi (thiếu cột, key JSON sai kiểu, embeddings.npy lệch thứ tự dòng...), Người 1 là người hiểu bảng dữ liệu nhất nên sửa nhanh.
Chạy thêm seed: kết quả chỉ đáng tin nếu lặp lại được. Người 1 đổi seed chia dev/pool (ví dụ 42, 43, 44), chạy lại pipeline và evaluate.py, xem phương pháp tốt nhất có vẫn thắng random không. Ghi vào phần "độ ổn định" của báo cáo.

Lưu ý: nếu đổi seed thì phải tạo CSV riêng (ví dụ image_table_public_seed43.csv), không ghi đè bản của cả nhóm.

Người 2: embedding
embed.py: biến mỗi ảnh thành một vector (CLIP). Đầu ra: embeddings.npy. Ảnh giống nhau về nội dung thì vector gần nhau.
select_embedding.py: lấy các ảnh lỗi ở dev làm "hạt giống", rồi tìm ảnh pool giống hạt giống nhất. Có hai chế độ:
centroid: lấy vector trung bình của tất cả hạt giống, chọn K ảnh pool gần vector trung bình đó nhất. Ưu điểm: ổn định. Nhược điểm: bị "trung bình hoá", mất các kiểu lỗi riêng lẻ.
max: với mỗi ảnh pool, tính độ giống với từng hạt giống rồi lấy giá trị cao nhất, chọn K ảnh có điểm cao nhất. Ưu điểm: bắt được nhiều kiểu lỗi khác nhau. Nhược điểm: nhạy với hạt giống nhiễu.

Đầu ra: selections/embedding_centroid_k100.csv và selections/embedding_max_k100.csv.

Người 3: heuristic từ đầu ra của detector

select_heuristics.py chọn ảnh chỉ dựa trên detections.json, không cần embedding:

confidence: ưu tiên ảnh mà detector "lưỡng lự", tức có nhiều box person điểm 0.1–0.5. Ý tưởng: người nhỏ thường bị detector thấy mờ mờ nhưng không đủ tự tin.
size: ưu tiên ảnh có nhiều box person rất nhỏ so với kích thước ảnh. Ý tưởng: cảnh có nhiều người ở xa thì dễ bỏ sót.
combo: cộng hai điểm trên (đã chuẩn hoá) với trọng số.

Đầu ra: 3 file selections/confidence_k100.csv, size_k100.csv, combo_k100.csv.

Người 4: evaluate.py

Đây là script chấm điểm, nơi duy nhất mở nhãn của pool. Nó làm:

Đọc mọi file trong selections/, kiểm tra đủ K ảnh, không trùng, nằm trong pool.
Với mỗi phương pháp, đếm trong K ảnh có bao nhiêu ảnh thật sự lỗi, ra Precision@K = số trúng / K.
So với random: chọn ngẫu nhiên K ảnh, lặp 50 lần (50 seed) để lấy trung bình. Lift = Precision@K của phương pháp / Precision@K của random. Lift 2 nghĩa là tìm lỗi nhiều gấp đôi random.
p-value: kiểm tra chênh lệch so với random có phải do may rủi không. p nhỏ (ví dụ < 0.05) thì phương pháp thắng thật.

Đầu ra: bảng phương pháp | K | số trúng | Precision@K | lift | p-value dùng làm kết quả chính của báo cáo.

Người 5: visualize.py và khung REPORT.md
visualize.py: vẽ ảnh minh họa cho phương pháp tốt nhất. Lấy ít nhất 3 ảnh đúng (có lỗi thật) và 3 ảnh sai, vẽ box GT và box dự đoán, tô người nhỏ bị bỏ sót. Slide yêu cầu "minh họa ít nhất 3 ảnh đúng hoặc sai", nên đây là bằng chứng định tính.
REPORT.md: khung báo cáo gồm câu hỏi, giả thuyết, dữ liệu, thiết kế thử nghiệm, kết quả, ảnh minh họa, hạn chế. Điền sẵn phần đã biết, để trống phần chờ kết quả. Người 5 cũng lo SOURCES.md (giấy phép dữ liệu).



Mỗi phương pháp ghi selections/<tên>_k100.csv, chỉ chọn từ pool và không dùng nhãn pool.

- Phút 75–100: Chấm điểm và phân tích
Chạy evaluate.py để có bảng: phương pháp, số trúng, Precision@K, lift, p-value.
Chạy visualize.py cho phương pháp tốt nhất, lấy ít nhất 3 ảnh đúng và 3 ảnh sai.
Phân tích ca sai và ghi hạn chế (crowd chưa xử lý, SSDlite 320px, một dataset).

- Phút 100–110: Đóng gói
Dán bảng và ảnh vào REPORT.md, kiểm tra README có đủ lệnh chạy lại từ đầu.

- Phút 110–120: Demo và phản biện
Mỗi người giải thích 1 phút phần mình. Dùng đúng thứ tự: dữ liệu → phương pháp → kết quả → hạn chế.