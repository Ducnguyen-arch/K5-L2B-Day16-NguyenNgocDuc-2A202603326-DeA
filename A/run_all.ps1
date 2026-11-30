# Chạy toàn bộ bài lab trên Windows (PowerShell), từ thư mục lab16\A
$ErrorActionPreference = "Stop"
python src\step1_prepare.py    # manifest + chia dev/pool (không đọc nhãn)
python src\step2_infer.py      # detector: base + zoom (không đọc nhãn)
python src\step3_tune_dev.py   # chọn tham số trên dev (đọc nhãn dev)
python src\step4_select.py     # chọn K ảnh cho 2 cách + KHOÁ danh sách
python src\step5_verify.py     # mở nhãn pool, xác minh, kết quả + ảnh minh hoạ
