# PicFusion

PicFusion chia ảnh 600 × 360 pixel thành 15 mảnh (3 hàng × 5 cột). Mạng EdgeCNN học cách nhận biết hai cạnh liền kề để bộ giải tìm cách ghép lại ảnh.

## Cài đặt

Chạy các lệnh từ thư mục gốc của repo trong môi trường Python của bạn.

```bash
python -m pip install -r requirements.txt
```

Nếu chạy thêm `train_puzzle_evaluator.py`, cài `python -m pip install -r requirements-evaluator.txt`.

## Chuẩn bị ảnh

**Hãy tách thư mục đầu vào và đầu ra trước khi chạy.** Theo mặc định, `process_img.py` đọc và ghi vào cùng thư mục `./` với cùng tên tệp, nên có thể ghi đè ảnh gốc.

1. Tạo thư mục `raw/` và đặt các ảnh huấn luyện nguyên vẹn (`.jpg` hoặc `.png`) trực tiếp trong đó.
2. Sửa hai biến ở đầu [process_img.py](process_img.py) như sau.

   ```python
   ORIGINAL_IMAGE_DIR = "./raw"
   PROCESSED_IMAGE_DIR = "./train_data"
   ```

3. Chạy `python process_img.py`. Script sẽ tạo thư mục `train_data/` và lưu ảnh đã đổi kích thước vào đó.

## Huấn luyện và ghép ảnh

1. Chạy `python train.py`. Mô hình học từ các cặp cạnh trong ảnh nguyên vẹn ở `train_data/`. Khi lỗi trên tập kiểm định giảm, script lưu trọng số vào `edge_cnn_best.pth`.
2. Tạo thư mục `data_train/` và đặt ảnh muốn thử vào đó. Lưu ý [solver.py](solver.py) đọc `./data_train`, còn [train.py](train.py) đọc `./train_data`.
3. Chạy `python solver.py` sau khi đã có tệp trọng số. Bộ giải chọn ngẫu nhiên một ảnh và hiển thị ảnh đầu vào cạnh kết quả ghép.

## Tạo thêm ảnh xáo trộn (tùy chọn)

Trong [shuffe.py](shuffe.py), đặt `INPUT_DIR = "./train_data"` và `OUTPUT_DIR = "./shuffled"` để các lần chạy sau không đọc lại ảnh vừa tạo.

```bash
python shuffe.py
```

Với mỗi ảnh đầu vào, script lưu một bản gốc và 10 bản xáo trộn theo cấu hình mặc định. Có thể thay đổi số bản bằng `NUM_SHUFFLES`.
