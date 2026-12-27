# Phát hiện đeo khẩu trang (CS406 - Lab 05)

Object detection với YOLO11s, hai lớp: `with_mask` (đeo đúng) và `without_mask` (không đeo hoặc đeo sai).

| Lớp (tập test) | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| with_mask | 0.970 | 0.913 | 0.958 | 0.703 |
| without_mask | 0.943 | 0.875 | 0.905 | 0.613 |
| Trung bình | 0.956 | 0.894 | 0.931 | 0.658 |

## Cài đặt

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics gradio matplotlib jupyter
```

## Chạy ứng dụng

```
python app.py
```

Mở http://127.0.0.1:7860, tải ảnh lên và bấm Submit. Trọng số đã huấn luyện nằm ở `runs/mask/weights/best.pt`.

## Huấn luyện lại

Đặt `MaskFaceDataset.zip` (853 ảnh, nhãn Pascal VOC, gồm thư mục `images/` và `annotations/`) cạnh notebook, rồi chạy `24521411_Lab05.ipynb`. Dataset không kèm trong repo.
