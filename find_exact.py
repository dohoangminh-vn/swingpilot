import cv2
import numpy as np

cap = cv2.VideoCapture('highway_hanoi.mp4')
# Search frames 3700 to 4400 step 25
for f in range(3700, 4400, 25):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/step_f{f}.jpg", cv2.resize(frame, (480, 270)))
cap.release()
print("Done step frames.")
