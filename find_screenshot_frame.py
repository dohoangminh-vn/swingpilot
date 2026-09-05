import cv2
import numpy as np

cap = cv2.VideoCapture('highway_hanoi.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Total frames: {total}, FPS: {fps}")

# Let's search from frame 3000 to 12000 in steps of 100 to find the tall brown unfinished building
for f in range(3000, min(10000, total), 150):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if not ret:
        break
    # In the screenshot, there is a tall building on the right. Let's sample and save thumbnails
    thumb = cv2.resize(frame, (320, 180))
    cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/find_f{f}.jpg", thumb)

cap.release()
print("Done sampling.")
