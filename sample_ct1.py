import cv2

cap = cv2.VideoCapture('ct1.mp4')
for f in [100, 500, 1000]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/ct1_f{f}.jpg", frame)
cap.release()
print("Saved ct1 frames.")
