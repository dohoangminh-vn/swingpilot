import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui

cap = cv2.VideoCapture('ct1.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 200)

det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-5.5, initial_yaw_deg=-1.9)

for f in range(200, 350):
    ret, frame = cap.read()
    if not ret:
        break
    res = det.detect(frame)
    if f in [220, 250, 300]:
        lead = res['lead']
        lanes = res['lanes']
        plan = res['plan']
        print(f"F{f}: speed={res['ego_speed_kmh']:.1f}km/h | lead_valid={lead['valid']}, dRel={lead.get('dRel', 0):.1f}m | left_p={lanes['left_near']['prob']:.2f}, right_p={lanes['right_near']['prob']:.2f}")
        ui = draw_flowpilot_ui(frame, res, det, fps=25.0, show_sidebar=True, show_lanes=True)
        cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/ct1_calib_f{f}.jpg", ui)

cap.release()
print("Done ct1 test.")
