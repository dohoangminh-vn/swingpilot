import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui

cap = cv2.VideoCapture('highway_hanoi.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 5500)
det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

for f in range(5500, 5565):
    ret, frame = cap.read()
    if not ret:
        break
    res = det.detect(frame)
    if f == 5559:
        lead = res['lead']
        lanes = res['lanes']
        plan = res['plan']
        print(f"=== Frame 5559 Detailed Analysis ===")
        print(f"Lead valid: {lead['valid']}, prob: {lead['prob']:.3f}")
        print(f"Lead: dRel={lead['dRel']:.2f}m, yRel={lead['yRel']:.2f}m")
        print(f"Plan X (0..10): {plan['x'][:10]}")
        print(f"Plan Y (0..10): {plan['y'][:10]}")
        d = lead['dRel']
        py = float(np.interp(d, plan['x'], plan['y']))
        print(f"Plan Y at dRel={d:.2f}m: {py:.2f}m, diff={lead['yRel'] - py:.2f}m")
        
        for name in ['left_far', 'left_near', 'right_near', 'right_far']:
            l = lanes[name]
            idx = np.searchsorted(det.X_IDXS, d)
            print(f"Lane {name:10s}: prob={l['prob']:.3f}, Y at {d:.1f}m: {l['y'][idx]:.2f}m")
            
        ui = draw_flowpilot_ui(frame, res, det, fps=25.0, show_sidebar=True, show_lanes=True)
        cv2.imwrite("C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/f5559_ui.jpg", ui)
        cv2.imwrite("C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/f5559_raw.jpg", frame)

cap.release()
