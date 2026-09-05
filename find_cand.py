import cv2
import glob
import numpy as np

# In the user screenshot, there's a green bumper truck on the right and a red curb on the left
# Let's inspect frames around 4000 to 7000
for f in range(3500, 7500, 200):
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    cap.release()
    if ret:
        cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/cand_f{f}.jpg", frame)
print("Saved candidates.")
