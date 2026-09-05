import cv2
from lead_detector import FlowpilotLeadDetector

cap = cv2.VideoCapture('highway_hanoi.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 5550)
det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

for f in range(5550, 5560):
    ret, frame = cap.read()
    res = det.detect(frame)
    if f == 5559:
        lanes = res['lanes']
        for name in ['left_far', 'left_near', 'right_near', 'right_far']:
            l = lanes[name]
            print(f"--- {name} (prob={l['prob']:.3f}) ---")
            print("X:", det.X_IDXS[:12])
            print("Y:", [round(float(y), 2) for y in l['y'][:12]])

cap.release()
