<h1 align="center">Hệ Thống Nhận Diện Sâu Bệnh Hại Lúa — YOLOv8 Thời Gian Thực</h1>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/EN-English-6e7781?style=for-the-badge" alt="English"></a>
  <a href="README.vi.md"><img src="https://img.shields.io/badge/VN-Ti%E1%BA%BFng%20Vi%E1%BB%87t-0969da?style=for-the-badge" alt="Tiếng Việt"></a>
</p>

Hệ thống **Computer Vision** hoàn chỉnh giúp phát hiện và theo dõi **8 loài côn trùng gây hại phổ biến trên cây lúa** theo thời gian thực bằng **YOLOv8n**, kỹ thuật tăng cường dữ liệu tùy chỉnh trên bộ dữ liệu **IP102**, cùng giao diện giám sát trực quan bằng **Streamlit** (`PestVision Command Center`) tích hợp theo dõi đối tượng BoT-SORT và báo cáo qua Telegram.

> **Bối cảnh dự án:** Được tách thành repository độc lập từ đồ án môn Deep Learning (`Project 2`), nhằm hỗ trợ nông dân và kỹ sư nông nghiệp nhận diện chính xác sâu hại từ ảnh, video hoặc camera trực tiếp — giảm thiểu tình trạng chẩn đoán nhầm và sử dụng sai thuốc bảo vệ thực vật.

---

## Tính năng chính

- **Đa dạng nguồn đầu vào:** Hỗ trợ tải nhiều ảnh cùng lúc, phân tích tệp video và giám sát trực tiếp qua Webcam.
- **Theo dõi đa đối tượng (Tracking):** Tích hợp **BoT-SORT** (`tracker="botsort.yaml"`) cho luồng video và webcam.
- **8 loài sâu hại lúa thực tế:** Đi kèm hệ tri thức nông nghiệp (tên tiếng Việt, tên khoa học, cơ chế gây hại và phác đồ xử lý khuyến nghị).
- **Báo cáo tự động:** Biểu đồ độ tin cậy, xuất nhật ký báo cáo `.txt` và tùy chọn gửi tổng kết qua **Telegram Bot**.

---

## Dữ liệu & Kỹ thuật Tăng cường (Augmentation)

Trích xuất **8 loài sâu hại lúa** từ bộ dữ liệu **IP102 Object Detection** (`913` ảnh gốc đã làm sạch và đồng bộ tọa độ bounding box từ Pascal VOC XML → YOLO):

| IP102 ID | Nhãn lớp | Tên tiếng Việt | Tên khoa học | Số ảnh gốc |
|---:|---|---|---|---:|
| 1 | `Sau_cuon_la_nho` | Sâu cuốn lá nhỏ | *Cnaphalocrocis medinalis* | 114 |
| 3 | `Ngai_buom_dem` | Ngài bướm đêm | *Cnaphalocrocis medinalis* (thành trùng) | 166 |
| 4 | `Sau_duc_than_2_cham` | Sâu đục thân 2 chấm | *Scirpophaga incertulas* | 81 |
| 5 | `Muoi_hanh` | Muỗi hành | *Orseolia oryzae* | 93 |
| 7 | `Ray_nau` | Rầy nâu | *Nilaparvata lugens* | 111 |
| 8 | `Ray_lung_trang` | Rầy lưng trắng | *Sogatella furcifera* | 78 |
| 10 | `Voi_voi_hai_lua` | Vòi voi hại lúa | *Echinocnemus squameus* | 153 |
| 11 | `Ray_xanh_hai_lua` | Rầy xanh hại lúa | *Nephotettix virescens* | 117 |
| | **Tổng cộng** | | | **913** |

### Quy trình Data Augmentation (Nhân 7 lần → 6.391 ảnh)

Để khắc phục tình trạng khan hiếm dữ liệu và mất cân bằng lớp, mỗi ảnh gốc được mở rộng thành 7 biến thể đồng bộ cả ảnh lẫn bounding box:
1. Ảnh gốc (`1×`)
2. Lật ngang đối xứng — Horizontal Flip (`1×`)
3. Xoay góc `±15°` (`2×`, xoay xuôi và xoay ngược)
4. Làm nhòe — Blur (`1×`)
5. Giảm sáng — Darkening (`1×`)
6. Lọc biên tăng tương phản — Edge Contrast (`1×`)

---

## Huấn luyện & Kết quả đánh giá

- **Kiến trúc:** `YOLOv8n` (`3.007.208` tham số, `8.1 GFLOPs`, `imgsz=640`)
- **Cấu hình huấn luyện:** `50 epochs`, `batch=16`, `AdamW`, `lr0=0.01`, `momentum=0.937`, tinh chỉnh trọng số loss & màu sắc chống ngụy trang (`box=8.5`, `cls=2.0`, `hsv_h=0.02`, `hsv_s=0.8`, `hsv_v=0.5`) trên **GPU NVIDIA Tesla T4** (~`3.8ms`/ảnh).

| Chỉ số | Baseline (Lần 1 — 913 ảnh gốc) | Tinh chỉnh + Augmented (Lần 2 — 6.391 ảnh) | Cải thiện |
|---|---:|---:|---:|
| **Precision** | 49,56% | **93,05%** | **+43,48%** |
| **Recall** | 64,87% | **94,44%** | **+29,57%** |
| **mAP@50** | 59,27% | **96,77%** | **+37,50%** |
| **mAP@50-95** | 34,86% | **66,81%** | **+31,95%** |

> **Ghi chú phương pháp luận:** Trong notebook huấn luyện lần 2, bước augmentation ngoại tuyến được thực hiện trước khi chia tập 70/15/15 (`val=960` ảnh sau tăng cường). Ở các phiên bản nâng cấp tiếp theo, việc chỉ áp dụng augmentation trên tập train sau khi chia tập sẽ cho kết quả đánh giá khắt khe hơn trên ảnh thực địa hoàn toàn mới.

---

## Công nghệ sử dụng

| Tầng | Công nghệ |
|---|---|
| **Deep Learning & CV** | Python, Ultralytics YOLOv8, PyTorch, OpenCV, Pillow, BoT-SORT |
| **Xử lý dữ liệu** | NumPy, Pandas, chuyển đổi nhãn Pascal VOC XML → YOLO |
| **Ứng dụng Demo & Cảnh báo** | Streamlit, Telegram Bot API (`requests`) |
| **Môi trường huấn luyện** | Google Colab (GPU NVIDIA Tesla T4) |

---

## Cấu trúc thư mục

```text
rice-pest-detection-yolov8/
├── app/
│   └── app.py                             # Ứng dụng Streamlit phát hiện & theo dõi thời gian thực
├── models/
│   └── yolov8n_pest_model_v2_final.pt     # Trọng số YOLOv8n đã huấn luyện (8 loài sâu hại lúa)
├── notebooks/
│   └── rice_pest_yolov8_ip102.ipynb       # Notebook chuẩn bị dữ liệu, augmentation, train & đánh giá
├── requirements.txt                       # Thư viện Python cần thiết
├── .env.example                           # Mẫu biến môi trường cho cảnh báo Telegram (tùy chọn)
├── .gitignore
├── README.md                              # Tài liệu tiếng Anh
└── README.vi.md                           # Tài liệu tiếng Việt
```

---

## Hướng dẫn cài đặt & chạy ứng dụng

### 1. Clone repo & cài đặt thư viện

```bash
git clone https://github.com/VinhKhangIT2023/rice-pest-detection-yolov8.git
cd rice-pest-detection-yolov8

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. (Tùy chọn) Cấu hình cảnh báo Telegram

Thiết lập biến môi trường (tham khảo `.env.example`) nếu muốn nhận báo cáo tổng kết qua Telegram:

```powershell
$env:TELEGRAM_TOKEN="your_telegram_bot_token"
$env:TELEGRAM_CHAT_ID="your_telegram_chat_id"
```

Nếu không cấu hình, ứng dụng vẫn chạy bình thường và tự động bỏ qua bước gửi Telegram.

### 3. Khởi chạy ứng dụng Streamlit

```bash
streamlit run app/app.py
```

Mở trình duyệt tại [http://localhost:8501](http://localhost:8501).

---

## Repository liên quan

- **Web bán hàng & quản lý nông nghiệp (Java):** [Pest_Management_Java](https://github.com/VinhKhangIT2023/Pest_Management_Java) — ứng dụng web tích hợp tra cứu và quản lý sâu hại lúa.
