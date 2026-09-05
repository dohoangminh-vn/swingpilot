import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui

for yaw in [0.0, 3.0, 5.0, 6.0]:
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    cap.set(cv2.CAP_PROP_POS_FRAMES, 5500)
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5, initial_yaw_deg=yaw)
    
    for f in range(5500, 5565):
        ret, frame = cap.read()
        if not ret:
            break
        res = det.detect(frame)
        if f == 5559:
            lead = res['lead']
            lanes = res['lanes']
            plan = res['plan']
            print(f"\n--- YAW = {yaw:+.1f} deg ---")
            print(f"Lead valid: {lead['valid']}, dRel={lead['dRel']:.1f}m, yRel={lead['yRel']:.2f}m, same_lane={lead['is_same_lane']}")
            d = lead['dRel']
            idx = np.searchsorted(det.X_IDXS, d)
            print(f"Left lane at {d:.1f}m: {lanes['left_near']['y'][idx]:.2f}m")
            print(f"Right lane at {d:.1f}m: {lanes['right_near']['y'][idx]:.2f}m")
            print(f"Plan at {d:.1f}m: {float(np.interp(d, plan['x'], plan['y'])):.2f}m")
            
            ui = draw_flowpilot_ui(frame, res, det, fps=25.0, show_sidebar=True, show_lanes=True)
            cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/yaw_{yaw}_f5559.jpg", ui)
            
    cap.release()
