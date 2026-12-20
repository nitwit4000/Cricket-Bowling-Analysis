from ultralytics import YOLO
import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "pitch-geometry-detector.pt"
VIDEO_PATH = PROJECT_ROOT / "bowling-videos" / "my-bowling.mp4"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "output_video.mp4"

model = YOLO(str(MODEL_PATH))
video = cv2.VideoCapture(str(VIDEO_PATH))
meters_per_pixel = 6.5 / 240

ret, frame = video.read()


fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
ret, frame = video.read()
height, width = frame.shape[:2]
video_writer = cv2.VideoWriter("output_video.mp4", fourcc, 5, (width, height))
#video_writer_2 = cv2.VideoWriter("output_video_2.mp4", fourcc, 5, (frame.shape[1], frame.shape[0]))
ball_detected = False
saved_coordinates = 0
speed = 0
positions = []
release_speed = 0
first = 0

while True:
    if not first: first = 1
    else: ret, frame = video.read()
    if not ret:
        break
    results = model(frame)
    frame_copy = frame.copy()
    annotated_frame = results[0].plot()
    '''for result in results:
        coords = result.boxes.xyxy
        boxes = result.boxes
        for i, box in enumerate(boxes):
            # Only use first six detections
            if result.names[int(box.cls[0])] == "sports ball" and box.conf[0].item() > 0.7 and len(positions) < 6:
                x1, y1, x2, y2 = map(int, coords[i])
                if not ball_detected:
                    ball_detected = True
                    positions.append(((x1 + x2) // 2, (y1 + y2) // 2))
                else:
                    cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                    positions.append((center_x, center_y))
    
    if len(positions) >= 2:
        total_distance = 0
        for i in range(1, len(positions)):
            x1, y1 = positions[i-1]
            x2, y2 = positions[i]

            dx = (x2 - x1) * meters_per_pixel
            dy = (y2 - y1) * meters_per_pixel

            distance = (dx**2 + dy**2)**0.5

            total_distance += distance
        
        fps = video.get(cv2.CAP_PROP_FPS)
        total_time = (len(positions) - 1) / fps

        release_speed = (total_distance / total_time) * 3.6
    if len(positions) == 6:
        cv2.putText(frame_copy, f"Speed: {release_speed:.2f} km/h", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    video_writer.write(frame_copy)'''
    video_writer.write(annotated_frame)
    cv2.imshow("Frames", annotated_frame)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

video.release()
video_writer.release()
cv2.destroyAllWindows()