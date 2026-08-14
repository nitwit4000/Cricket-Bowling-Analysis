from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO("models/pitch-geometry-detector.pt")
video = cv2.VideoCapture("bowling-videos/my-bowling.mp4")

ret, frame = video.read()

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
height, width = frame.shape[:2]
video_writer = cv2.VideoWriter("output_video.mp4", fourcc, 5, (width, height))

def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

pitch_points = [
    (0.00, 0.00),   # stump center
    (0.00, 20.00),  #other stump center
    (-0.66, 0.00),   # bowling crease
    (-0.66, 1.22),   # popping crease
]

img_points = []
center = None
results = None
main_frame = frame.copy()
results = model(frame)

'''while True:
    ret, frame = video.read()
    if not ret:
        break
    results = model(frame)
    annotated_frame = results[0].plot()
    for result in results:
        boxes = result.boxes
        for i, box in enumerate(boxes):
            if result.names[int(box.cls[0])] == "stumps" and box.conf[0].item() > 0.4:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                center = box_center((x1, y1, x2, y2))
                img_points.append((center, "stumps"))
            if result.names[int(box.cls[0])] == "popping-crease" and box.conf[0].item() > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                center = box_center((x1, y1, x2, y2))
                img_points.append((center, "popping-crease"))
            if result.names[int(box.cls[0])] == "bowling-crease" and box.conf[0].item() > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                center = box_center((x1, y1, x2, y2))
                img_points.append((center, "bowling-crease"))
    video_writer.write(annotated_frame)

#img_points.append(center)'''

for result in results:
    boxes = result.boxes
    for i, box in enumerate(boxes):
        if result.names[int(box.cls[0])] == "stumps" and box.conf[0].item() > 0.5:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center = box_center((x1, y1, x2, y2))
            img_points.append((center, "stumps"))
        if result.names[int(box.cls[0])] == "popping-crease" and box.conf[0].item() > 0.5:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center = box_center((x1, y1, x2, y2))
            img_points.append((center, "popping-crease"))
        if result.names[int(box.cls[0])] == "bowling-crease" and box.conf[0].item() > 0.5:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center = box_center((x1, y1, x2, y2))
            img_points.append((center, "bowling-crease"))

print(len(pitch_points), len(img_points))

stump_pts = sorted([pt for pt, label in img_points if label == "stumps"], key=lambda x: x[1], reverse=True) 
print(stump_pts)
bowling_crease_pts = [pt for pt, label in img_points if label == "bowling-crease"]
popping_crease_pts = [pt for pt, label in img_points if label == "popping-crease"]
img_points = [stump_pts[0], stump_pts[1], bowling_crease_pts[0], popping_crease_pts[0]]
print(img_points)

pitch_points = np.array(pitch_points, dtype=np.float32)
img_points = np.array(img_points, dtype=np.float32)

print(main_frame is None)

H, mask = cv2.findHomography(img_points, pitch_points, method = cv2.RANSAC)
print(H, mask)

for point in img_points:
    x, y = map(int, point)
    cv2.circle(main_frame, (x, y), 8, (0, 0, 255), -1)

birdseye = cv2.warpPerspective(
    main_frame,
    H,
    (600, 1200)
)

cv2.imshow("Bird's Eye", birdseye)

cv2.waitKey(0)
video_writer.release()
cv2.destroyAllWindows()