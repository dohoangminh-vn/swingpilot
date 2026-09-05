import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

cap = cv2.VideoCapture('highway_hanoi.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 3400)
det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

for f in range(3400, 3795):
    ret, frame = cap.read()
    if not ret:
        break
    res = det.detect(frame)
    if f == 3788:
        lead = res['lead']
        lanes = res['lanes']
        plan = res['plan']
        
        print(f"Frame 3788 Analysis:")
        print(f"Camera pitch: {np.degrees(det.pitch_rad):.2f} deg, yaw: {np.degrees(det.yaw_rad):.2f} deg")
        print(f"Lead valid: {lead['valid']}, prob: {lead['prob']:.3f}")
        print(f"Lead: dRel={lead['dRel']:.2f}m, yRel={lead['yRel']:.2f}m, vRel={lead['vRel']:.2f}m/s")
        print(f"Plan X (first 10): {plan['x'][:10]}")
        print(f"Plan Y (first 10): {plan['y'][:10]}")
        d = lead['dRel']
        py = float(np.interp(d, plan['x'], plan['y']))
        print(f"Plan Y at dRel={d:.2f}m: {py:.2f}m, diff={lead['yRel'] - py:.2f}m")
        
        print(f"Lanes left_near prob={lanes['left_near']['prob']:.3f}, right_near prob={lanes['right_near']['prob']:.3f}")
        print(f"Lanes left_far prob={lanes['left_far']['prob']:.3f}, right_far prob={lanes['right_far']['prob']:.3f}")
        
        idx = np.searchsorted(det.X_IDXS, d)
        print(f"Left lane Y at d: {lanes['left_near']['y'][idx]:.2f}m")
        print(f"Right lane Y at d: {lanes['right_near']['y'][idx]:.2f}m")
        
        # Save raw model view
        cv2.imwrite("C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/f3788_raw.jpg", frame)
        cv2.imwrite("C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/f3788_modelview.jpg", res['model_view'])

cap.release()
