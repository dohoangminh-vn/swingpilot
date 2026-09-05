import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

cap = cv2.VideoCapture('highway_hanoi.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 5500)
det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

print(f"{'Frame':>5} | {'dRel':>5} | {'yRel':>6} | {'Left_B':>6} | {'Right_B':>7} | {'Plan_Y':>6} | {'OldSame':>7} | {'NewSame':>7}")
print("-" * 75)

for f in range(5500, 5650):
    ret, frame = cap.read()
    if not ret:
        break
    res = det.detect(frame)
    lead = res['lead']
    lanes = res['lanes']
    plan = res['plan']
    
    if lead['valid']:
        d = lead['dRel']
        y = lead['yRel']
        
        # Left and right bounds at d
        idx = np.searchsorted(det.X_IDXS, d)
        idx = max(1, min(idx, len(det.X_IDXS) - 1))
        ratio = (d - det.X_IDXS[idx - 1]) / max(det.X_IDXS[idx] - det.X_IDXS[idx - 1], 1e-4)
        
        l_prob = lanes['left_near']['prob']
        r_prob = lanes['right_near']['prob']
        l_b = float(lanes['left_near']['y'][idx - 1] * (1 - ratio) + lanes['left_near']['y'][idx] * ratio)
        r_b = float(lanes['right_near']['y'][idx - 1] * (1 - ratio) + lanes['right_near']['y'][idx] * ratio)
        
        py = float(np.interp(d, plan['x'], plan['y']))
        
        # PROPOSED LOGIC:
        # 1. Path corridor check
        in_corridor = abs(y - py) <= 1.20
        
        # 2. Strict lane boundary rejection:
        # If left lane is clearly detected, vehicle cannot be significantly to the left of it!
        rejected_left = (l_prob > 0.35) and (y < l_b - 0.15)
        # If right lane is clearly detected, vehicle cannot be significantly to the right of it!
        rejected_right = (r_prob > 0.35) and (y > r_b + 0.15)
        
        if rejected_left or rejected_right:
            new_same = False
        else:
            new_same = in_corridor
            
        if f in [5500, 5520, 5540, 5555, 5559, 5570, 5590, 5610, 5630]:
            print(f"{f:5d} | {d:5.1f} | {y:+6.2f} | {l_b:+6.2f} | {r_b:+7.2f} | {py:+6.2f} | {str(lead['is_same_lane']):>7} | {str(new_same):>7}")

cap.release()
