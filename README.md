# PicFusion

PicFusion chia ảnh 600 × 360 pixel thành 15 mảnh (3 hàng × 5 cột). Mạng EdgeCNN học cách nhận biết hai cạnh liền kề để bộ giải tìm cách ghép lại ảnh.

## Cài đặt

Chạy các lệnh từ thư mục gốc của repo trong môi trường Python của bạn.

```bash
python -m pip install -r requirements.txt
```

Nếu chạy thêm `train_puzzle_evaluator.py`, cài `python -m pip install -r requirements-evaluator.txt`.

## Chuẩn bị ảnh

Đặt ảnh gốc vào `raw/`, sau đó chạy `python process_img.py`. Script lưu ảnh 600 × 360 vào `train_data/`. Dùng `--input` và `--output` để chọn hai thư mục khác nhau.

## Chạy thử từ đầu đến cuối

Ví dụ sau dùng ảnh `raw/example.png`. Chạy từ thư mục gốc với Python 3.11 sau khi cài các thư viện ở trên.

```bash
python process_img.py
python train.py --input train_data --epochs 1 --seed 42 --checkpoint results/demo.pth
python shuffe.py --seed 42 --count 2
python solver.py --image shuffled/example_shuffle_0001.jpg --checkpoint results/demo.pth --output results/solved.png --candidates 2 --seed 42
```

Mở `results/solved.png` để xem ảnh ghép. Một epoch và hai phương án cho vùng trung tâm chỉ đủ để kiểm tra quy trình. Khi đánh giá, hãy dùng ảnh chưa xuất hiện trong tập huấn luyện.

## Mô hình ghép ảnh như thế nào?

1. **Tạo cặp cạnh.** Mỗi ảnh có 15 mảnh 120 × 120. Có 12 cặp trái–phải và 10 cặp trên–dưới liền kề. Script lấy thêm 22 cặp âm. Các dải cạnh ngang rộng 8 pixel được xoay để có cùng hướng với cạnh dọc.
2. **Học đặc trưng.** EdgeCNN biến mỗi dải thành một vector 128 chiều. Hàm mất mát contrastive kéo các cạnh khớp nhau lại gần và đẩy các cặp âm ra xa. Script lưu trọng số khi lỗi kiểm định giảm.
3. **Ghép ảnh.** Bộ giải so sánh các vector bằng độ tương đồng cosine, tìm vùng giữa 3 × 3 bằng beam search, ghép hai cột ngoài rồi thử đổi vị trí các mảnh để giảm chi phí.

## Tùy chọn thường dùng

| Lệnh | Hành vi mặc định |
| --- | --- |
| `python train.py` | Đọc ảnh nguyên vẹn trong `train_data/`, chạy 50 epoch và lưu `edge_cnn_best.pth`. |
| `python shuffe.py` | Tạo một bản gốc và 10 ảnh xáo trộn cho mỗi ảnh trong `train_data/`, ghi vào `shuffled/`. |
| `python solver.py` | Chọn một ảnh trong `data_train/`, đọc `edge_cnn_best.pth` và mở cửa sổ so sánh. |

Dùng `--image` để chọn tệp cụ thể và `--output` để lưu ảnh khi không có màn hình. Chạy từng lệnh với `--help` để xem các tham số. Đổi tên tệp đầu ra nếu muốn giữ kết quả của lần chạy trước.

## Kiểm thử

```bash
python -m unittest discover -s tests -v
```

Các bài kiểm thử tự tạo ảnh trong thư mục tạm, không cần tải dữ liệu hoặc trọng số.
