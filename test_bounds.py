import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

def check():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    cap.set(cv2.CAP_PROP_POS_FRAMES, 3800)
    ret, frame = cap.read()
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)
    res = det.detect(frame)
    lanes = res['lanes']
    lead = res['lead']
    plan = res['plan']

    left = lanes['left_near']
    right = lanes['right_near']
    d = lead['dRel']
    idx = np.searchsorted(det.X_IDXS, d)
    ratio = (d - det.X_IDXS[idx - 1]) / max(det.X_IDXS[idx] - det.X_IDXS[idx - 1], 1e-4)
    l_bound = float(left['y'][idx - 1] * (1 - ratio) + left['y'][idx] * ratio)
    r_bound = float(right['y'][idx - 1] * (1 - ratio) + right['y'][idx] * ratio)

    plan_y = float(np.interp(d, plan['x'], plan['y']))

    print(f"Lead dRel: {d:.1f} m, yRel: {lead['yRel']:+.2f} m")
    print(f"Left lane prob: {left['prob']:.2f}, Right lane prob: {right['prob']:.2f}")
    print(f"Left bound: {l_bound:.2f} m, Right bound: {r_bound:.2f} m")
    print(f"Tolerance range: [{l_bound - 0.35:.2f}, {r_bound + 0.35:.2f}]")
    print(f"Lead in tolerance range: {(l_bound - 0.35) <= lead['yRel'] <= (r_bound + 0.35)}")
    print(f"Plan y at {d:.1f}m: {plan_y:+.2f} m")
    print(f"Lead offset from driving path (yRel - plan_y): {lead['yRel'] - plan_y:+.2f} m")

if __name__ == '__main__':
    check()
