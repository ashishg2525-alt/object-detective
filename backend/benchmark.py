import glob
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

def benchmark_model(weights_path="yolov8n.pt", image_dir=None, runs=50):
    print(f"\n--- Benchmarking {weights_path} ---")
    model = YOLO(weights_path)

    # Gather test images or generate synthetic 640x480 frames if no folder provided
    frames = []
    if image_dir and os.path.isdir(image_dir):
        paths = glob.glob(os.path.join(image_dir, "*.[jp][pn]g"))
        frames = [cv2.imread(p) for p in paths if cv2.imread(p) is not None]

    if not frames:
        print(f"No image folder provided—using {runs} synthetic 640x480 test frames.")
        frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(runs)]

    # Warmup pass (initializes PyTorch graph/memory)
    model.predict(frames[0], conf=0.45, verbose=False)

    latencies = []
    for i in range(runs):
        frame = frames[i % len(frames)]
        start = time.perf_counter()
        model.predict(frame, conf=0.45, verbose=False)
        latencies.append((time.perf_counter() - start) * 1000)

    avg_ms = sum(latencies) / len(latencies)
    fps = 1000.0 / avg_ms

    print(f"Total Frames Tested : {runs}")
    print(f"Average Latency     : {avg_ms:.2f} ms/frame")
    print(f"Min / Max Latency   : {min(latencies):.2f} ms / {max(latencies):.2f} ms")
    print(f"Throughput          : {fps:.1f} FPS")
    return avg_ms, fps

if __name__ == "__main__":
    # Optional: pass a folder path like image_dir="test_images"
    benchmark_model("yolov8n.pt", image_dir=None, runs=50)