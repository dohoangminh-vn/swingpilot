import cv2
from lead_detector import FlowpilotLeadDetector

cap = cv2.VideoCapture('highway_hanoi.mp4')
start_frame = 3400
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

print("Scanning for frame where dRel is ~14.4m:")
for f in range(start_frame, 4500):
    ret, frame = cap.read()
    if not ret:
        break
    res = det.detect(frame)
    lead = res['lead']
    lanes = res['lanes']
    plan = res['plan']
    if lead['valid'] and 14.0 <= lead['dRel'] <= 14.8:
        print(f"Match frame {f}: dRel={lead['dRel']:.2f}, yRel={lead['yRel']:.2f}, is_same_lane={lead['is_same_lane']}")
        # Save this frame
        cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/user_match_f{f}.jpg", frame)

cap.release()
