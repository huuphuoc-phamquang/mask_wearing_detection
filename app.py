"""Demo Lab05: tải ảnh lên, phát hiện người đeo / không đeo khẩu trang. Chạy: .venv\\Scripts\\python app.py"""
from pathlib import Path

import gradio as gr
from ultralytics import YOLO

model = YOLO(Path(__file__).parent / 'runs/mask/weights/best.pt')


def detect(image, conf):
    if image is None:
        return None, 'Chưa có ảnh.'
    r = model.predict(image, imgsz=640, conf=conf, verbose=False)[0]
    cls = r.boxes.cls.int().tolist()
    text = f'Đeo khẩu trang đúng: {cls.count(0)} | Không đeo: {cls.count(1)}'
    return r.plot()[..., ::-1], text


gr.Interface(
    detect,
    [gr.Image(type='pil', label='Ảnh đầu vào'), gr.Slider(0.05, 0.95, 0.25, step=0.05, label='Ngưỡng tin cậy')],
    [gr.Image(label='Kết quả'), gr.Textbox(label='Thống kê')],
    title='Phát hiện đeo khẩu trang',
    flagging_mode='never',
).launch()
