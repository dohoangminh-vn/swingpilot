import cv2
from lead_detector import FlowpilotLeadDetector

cap = cv2.VideoCapture('highway_hanoi.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 5450)
det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

print("Scanning around 5450-5550:")
for f in range(5450, 5560):
    ret, frame = cap.read()
    if not ret:
        break
    res = det.detect(frame)
    lead = res['lead']
    lanes = res['lanes']
    plan = res['plan']
    if lead['valid']:
        print(f"F{f}: dRel={lead['dRel']:.1f}m, yRel={lead['yRel']:.2f}m, same_lane={lead['is_same_lane']}, prob={lead['prob']:.2f}")

cap.release()
