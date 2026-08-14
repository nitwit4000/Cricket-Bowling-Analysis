import cv2
import numpy as np

video = cv2.VideoCapture("bowling-videos/my-bowling.mp4")
ret, frame = video.read()
main_frame = frame.copy()

points = []

def click_point(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        cv2.circle(frame, (x, y), 8, (0, 0, 255), -1)
        cv2.imshow("Select Points", frame)
        print(f"Point {len(points)}: ({x}, {y})")

cv2.imshow("Select Points", frame)
cv2.setMouseCallback("Select Points", click_point)

print("Click these four points:")
print("1. Left end of bowling crease")
print("2. Right end of bowling crease")
print("3. Left end of popping crease")
print("4. Right end of popping crease")

while len(points) < 4:
    cv2.waitKey(1)

cv2.destroyWindow("Select Points")

img_points = np.float32(points)

pitch_points = np.float32([
    [100, 1000],     # left bowling crease
    [500, 1000],     # right bowling crease
    [100, 100],    # left popping crease
    [500, 100]    # right popping crease
])

H, mask = cv2.findHomography(
    img_points,
    pitch_points
)

print("H:")
print(H)

birdseye = cv2.warpPerspective(
    main_frame,
    H,
    (600, 1200)
)

cv2.imshow("Original", main_frame)
cv2.imshow("Bird's Eye", birdseye)

cv2.waitKey(0)
cv2.destroyAllWindows()