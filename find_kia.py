import cv2

cap = cv2.VideoCapture('highway_hanoi.mp4')
for f in range(5400, 5520, 10):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/kia_f{f}.jpg", frame)
cap.release()
print("Saved kia frames.")
