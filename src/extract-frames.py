import cv2
from ultralytics import YOLO




model = YOLO("ball-detector.pt")
total_frames = 0
for video_num in range(1, 31):
    if video_num == 1: video = cv2.VideoCapture("bowling-videos/my-bowling.mp4")
    else: video = cv2.VideoCapture(f"bowling-videos/my-bowling{video_num}.mp4")
    saved = 0
    frame_num = 0
    balls_before = 0
    while True:
        ret, frame = video.read()
        if not ret:
            break
        # Saves frames without a ball
        results = model(frame)
        balls_now = 0
        for result in results:
            coords = result.boxes.xyxy
            boxes = result.boxes
            for i, box in enumerate(boxes):
                if result.names[int(box.cls[0])] == "ball":
                    balls_now += 1
                    break
        if balls_now < balls_before:
            height, width = frame.shape[:2]
            scaled_frame = cv2.resize(frame, (height * 2, width * 2))
            cv2.imwrite(f"frames/frame_{video_num}_{saved:04d}.jpg", scaled_frame)
            saved += 1
            total_frames += 1
        '''if frame_num % 5 == 0:
            height, width = frame.shape[:2]
            scaled_frame = cv2.resize(frame, (height * 2, width * 2))
            cv2.imwrite(f"frames/frame_{video_num}_{saved:04d}.jpg", scaled_frame)
            saved += 1
            total_frames += 1'''
        balls_before = balls_now
        frame_num += 1

print(total_frames)
video.release()