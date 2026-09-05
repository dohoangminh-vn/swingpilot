import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

def scan_curves():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

    # Sample every 150 frames from 3500 to 12000
    for f in range(3500, 12001, 300):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if not ret:
            break
        res = det.detect(frame)
        lead = res['lead']
        plan = res['plan']
        lanes = res['lanes']
        
        # Check lane curvature: difference between near and far y
        plan_curv = plan['y'][-1] - plan['y'][5] if len(plan['y']) > 5 else 0.0
        
        if lead['valid']:
            d = lead['dRel']
            plan_y = float(np.interp(d, plan['x'], plan['y']))
            offset_to_path = lead['yRel'] - plan_y
            print(f"Frame {f:5d} ({f/30:5.1f}s): Curv={plan_curv:+5.2f}m | Lead d={d:4.1f}m, yRel={lead['yRel']:+5.2f}m, Path_Y={plan_y:+5.2f}m, Offset={offset_to_path:+5.2f}m | SameLane={lead['is_same_lane']} | L_prob={lanes['left_near']['prob']:.2f}, R_prob={lanes['right_near']['prob']:.2f}")

    cap.release()

if __name__ == '__main__':
    scan_curves()
