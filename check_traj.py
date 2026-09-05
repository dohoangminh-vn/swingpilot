import cv2
import numpy as np

# Let's check frames 5200, 5300, 5400, 5500, 5600, 5700
cap = cv2.VideoCapture('highway_hanoi.mp4')
for f in [5200, 5300, 5400, 5500, 5600, 5700]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/traj_f{f}.jpg", frame)
cap.release()
print("Saved trajectory frames.")
