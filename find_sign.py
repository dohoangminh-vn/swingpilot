import cv2
import numpy as np

# Let's search every 30 frames from 3000 to 10000 to find frames with the truck
cap = cv2.VideoCapture('highway_hanoi.mp4')
print("Searching for the truck frame...")

for f in range(3000, 10000, 30):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if not ret:
        break
    
    # In the user screenshot, there's a big wooden truck in the upper-middle right
    # and a black car in front, and 300m sign.
    # Let's crop the right area where "300 m" sign might be: x: 70%..85%, y: 50%..70%
    # The 300m sign is green with white text "300 m"
    h, w = frame.shape[:2]
    roi = frame[int(h*0.55):int(h*0.75), int(w*0.70):int(w*0.85)]
    # Check for green pixels of 300m sign: BGR: B low, G high, R low
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Green sign in HSV: H: 60..85, S: 100..255, V: 100..255
    mask = cv2.inRange(hsv, (45, 80, 80), (85, 255, 255))
    green_px = np.sum(mask > 0)
    
    if green_px > 50:
        print(f"Found green sign candidate at frame {f} (px={green_px})")
        cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/sign_cand_{f}.jpg", frame)

cap.release()
print("Done search.")
