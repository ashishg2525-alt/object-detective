import base64
import time
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from database import get_recent_logs, init_db, log_detections

app = FastAPI(title="Real-Time Object Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()
model = YOLO("yolov8n.pt")


def run_inference(image_bytes: bytes, conf_threshold: float, source: str):
    start_time = time.perf_counter()

    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model.predict(frame, conf=conf_threshold, verbose=False)[0]

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        detections.append({
            "label": label,
            "confidence": round(conf, 3),
            "bbox": [x1, y1, x2, y2]
        })

        cv2.rectangle(frame, (x1, y1), (x2, y2), (16, 185, 129), 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(frame, text, (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (16, 185, 129), 2)

    latency_ms = (time.perf_counter() - start_time) * 1000
    fps = round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0

    _, buffer = cv2.imencode(".jpg", frame)
    encoded_img = base64.b64encode(buffer).decode("utf-8")

    log_detections(source, detections, latency_ms)

    return {
        "image_base64": f"data:image/jpeg;base64,{encoded_img}",
        "detections": detections,
        "count": len(detections),
        "latency_ms": round(latency_ms, 2),
        "fps": fps
    }


@app.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    conf: float = Form(0.45),
    source: str = Form("upload")
):
    image_bytes = await file.read()
    return run_inference(image_bytes, conf, source)


@app.get("/logs")
def fetch_logs():
    return {"logs": get_recent_logs(20)}