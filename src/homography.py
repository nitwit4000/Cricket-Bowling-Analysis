from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "pitch-geometry-detector.pt"
VIDEO_PATH = PROJECT_ROOT / "bowling-videos" / "my-bowling.mp4"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "output_video.mp4"

model = YOLO(str(MODEL_PATH))
video = cv2.VideoCapture(str(VIDEO_PATH))

def box_center(box, type):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, y2) if type == "stumps" else ((x1 + x2) // 2, (y1 + y2) // 2)

def transform(results):
    pitch_points = [
        (0.00, 0.00),   # stump center
        (0.00, 20.1168),  #other stump center
        (-1.2192, 1.2192),   # popping crease left edge
        (-0.1143, 1.2192),   # popping crease overlapping with stumps
    ]

    img_points = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            if result.names[int(box.cls[0])] == "stumps" and box.conf[0].item() > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                center = box_center((x1, y1, x2, y2), "stumps")
                img_points.append((center, "stumps"))
            if result.names[int(box.cls[0])] == "popping-crease" and box.conf[0].item() > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                img_points.append(((x1, y1, x2, y2), "popping-crease")) #storing endpoints of bounding box

    stump_pts = sorted([pt for pt, label in img_points if label == "stumps"], key=lambda x: x[1], reverse=True)
    bowling_crease_pts = [pt for pt, label in img_points if label == "bowling-crease"]
    popping_crease_pts = [pt for pt, label in img_points if label == "popping-crease"]
    if len(popping_crease_pts) == 0 or len(stump_pts) <= 1:
        return None
    img_points = [stump_pts[0], stump_pts[1], popping_crease_pts[0][:2], popping_crease_pts[0][2:]]

    pitch_points = np.array(pitch_points, dtype=np.float32)
    img_points = np.array(img_points, dtype=np.float32)

    M, mask = cv2.findHomography(img_points, pitch_points, method = 0)
    #print(M)
    if M is None or not np.isfinite(M).all(): 
        return None

    img_points = img_points.reshape(-1, 1, 2)
    print("Calibration points:", cv2.perspectiveTransform(img_points.reshape(-1, 1, 2), M))
    #print()
    #print("Pitch coordinates:", pitch_coordinates)
    return M

if not video.isOpened(): raise Exception("Video could not be opened.")
ret, frame = video.read()
if not ret:
    raise Exception("Could not read the first video frame.")

coord_list = []
results = model(frame, verbose = False)
M = transform(results)
while ret:
    if results is None: 
        results = model(frame, verbose = False)
        if M is None: M = transform(results)
    if M is None: 
        ret, frame = video.read()
        results = None
        continue
    for result in results:
        boxes = result.boxes
        for box in boxes:
            if result.names[int(box.cls[0])] == "ball" and box.conf[0].item() > 0.4:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                ball_x = (x1 + x2) / 2
                ball_y = y2
                ball_pt = np.array([[[ball_x, ball_y]]], dtype=np.float32)
                coords = cv2.perspectiveTransform(ball_pt, M)
                print(coords)
                coord_list.append(coords)
                cv2.imshow("Ball Frame", frame)
                if cv2.waitKey(30) & 0xFF == ord('q'):
                    break
    ret, frame = video.read()
    results = None

print("Coordinate list:", coord_list)
cv2.destroyAllWindows()