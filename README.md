<h1 align="center">Rice Pest Detection System — Real-Time YOLOv8 Computer Vision</h1>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/EN-English-0969da?style=for-the-badge" alt="English"></a>
  <a href="README.vi.md"><img src="https://img.shields.io/badge/VN-Ti%E1%BA%BFng%20Vi%E1%BB%87t-6e7781?style=for-the-badge" alt="Tiếng Việt"></a>
</p>

An end-to-end **Computer Vision** system for detecting and tracking **8 major rice pest species** in real time using **YOLOv8n**, custom data augmentation on the **IP102** dataset, and an interactive **Streamlit** monitoring dashboard (`PestVision Command Center`) with BoT-SORT tracking and automated Telegram reporting.

> **Project Context:** Extracted as a standalone portfolio repository from my Deep Learning coursework (`Project 2`). Designed to help farmers and agronomists identify rice pests accurately from field photos, videos, or live cameras — reducing misdiagnosis and improper pesticide usage.

---

## Key Features

- **Multi-Source Inference:** Supports batch image upload, video file processing, and live webcam streaming.
- **Multi-Object Tracking:** Integrates **BoT-SORT** (`tracker="botsort.yaml"`) for consistent pest tracking across video and webcam frames.
- **8 Practical Rice Pest Classes:** Covers common Vietnamese rice pests with localized names, scientific taxonomy, biological damage mechanisms, and recommended treatment protocols.
- **Automated Reporting:** Generates confidence summary charts, downloadable `.txt` diagnostic logs, and optional **Telegram Bot** alert summaries.

---

## Dataset & Custom Augmentation

Extracted **8 rice pest classes** from the public **IP102 Object Detection dataset** (`913` cleaned original images with synchronized Pascal VOC → YOLO bounding box annotations):

| IP102 ID | Class Label | Vietnamese Name | Scientific Name | Original Images |
|---:|---|---|---|---:|
| 1 | `Sau_cuon_la_nho` | Sâu cuốn lá nhỏ | *Cnaphalocrocis medinalis* | 114 |
| 3 | `Ngai_buom_dem` | Ngài bướm đêm | *Cnaphalocrocis medinalis* (adult) | 166 |
| 4 | `Sau_duc_than_2_cham` | Sâu đục thân 2 chấm | *Scirpophaga incertulas* | 81 |
| 5 | `Muoi_hanh` | Muỗi hành | *Orseolia oryzae* | 93 |
| 7 | `Ray_nau` | Rầy nâu | *Nilaparvata lugens* | 111 |
| 8 | `Ray_lung_trang` | Rầy lưng trắng | *Sogatella furcifera* | 78 |
| 10 | `Voi_voi_hai_lua` | Vòi voi hại lúa | *Echinocnemus squameus* | 153 |
| 11 | `Ray_xanh_hai_lua` | Rầy xanh hại lúa | *Nephotettix virescens* | 117 |
| | **Total** | | | **913** |

### Augmentation Pipeline (7× Expansion → 6,391 Images)

To mitigate data scarcity and class imbalance across the 8 species, each original image was expanded into 7 synchronized image+bounding-box variants:
1. Original image (`1×`)
2. Horizontal flip (`1×`)
3. Rotation `±15°` (`2×`, clockwise & counter-clockwise)
4. Gaussian blur (`1×`)
5. Low-light darkening (`1×`)
6. Edge contrast enhancement (`1×`)

---

## Model Training & Evaluation Results

- **Architecture:** `YOLOv8n` (`3,007,208` parameters, `8.1 GFLOPs`, `imgsz=640`)
- **Training Setup:** `50 epochs`, `batch=16`, `AdamW`, `lr0=0.01`, `momentum=0.937`, tuned loss & color-jitter weights (`box=8.5`, `cls=2.0`, `hsv_h=0.02`, `hsv_s=0.8`, `hsv_v=0.5`) on **NVIDIA Tesla T4 GPU** (~`3.8ms` inference / image).

| Metric | Baseline (v1 — Original 913 imgs) | Tuned + Augmented (v2 — 6,391 imgs) | Gain |
|---|---:|---:|---:|
| **Precision** | 49.56% | **93.05%** | **+43.48%** |
| **Recall** | 64.87% | **94.44%** | **+29.57%** |
| **mAP@50** | 59.27% | **96.77%** | **+37.50%** |
| **mAP@50-95** | 34.86% | **66.81%** | **+31.95%** |

> **Methodology Note:** In the v2 training notebook, offline augmentation was applied prior to the 70/15/15 split (`val=960` augmented images). In future iterations, applying offline augmentation strictly inside the training split (post-split) will provide an even stricter unbiased benchmark on unseen field photos.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Deep Learning & CV** | Python, Ultralytics YOLOv8, PyTorch, OpenCV, Pillow, BoT-SORT |
| **Data Processing** | NumPy, Pandas, Pascal VOC XML → YOLO conversion |
| **Web Demo & Alerts** | Streamlit, Telegram Bot API (`requests`) |
| **Training Environment** | Google Colab (NVIDIA Tesla T4 GPU) |

---

## Repository Structure

```text
rice-pest-detection-yolov8/
├── app/
│   └── app.py                             # Streamlit real-time detection & tracking dashboard
├── models/
│   └── yolov8n_pest_model_v2_final.pt     # Trained YOLOv8n weights (8 rice pest classes)
├── notebooks/
│   └── rice_pest_yolov8_ip102.ipynb       # End-to-end dataset prep, augmentation, training & eval
├── requirements.txt                       # Python runtime dependencies
├── .env.example                           # Optional Telegram Bot environment variables
├── .gitignore
├── README.md                              # English documentation
└── README.vi.md                           # Vietnamese documentation
```

---

## Getting Started

### 1. Clone & Install Dependencies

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

### 2. (Optional) Configure Telegram Alerts

Set environment variables (or copy `.env.example`) if you want detection summaries sent to Telegram:

```powershell
$env:TELEGRAM_TOKEN="your_telegram_bot_token"
$env:TELEGRAM_CHAT_ID="your_telegram_chat_id"
```

If left unset, the app runs normally and simply skips sending Telegram notifications.

### 3. Launch the Streamlit App

```bash
streamlit run app/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Related Repository

- **Java Web Storefront Integration:** [Pest_Management_Java](https://github.com/VinhKhangIT2023/Pest_Management_Java) — companion web application for agricultural product browsing and pest management.
