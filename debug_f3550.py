import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

def run():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    start_frame = 3400
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

    # Run continuously to frame 3550 so RNN state is identical
    for i in range(151):
        ret, frame = cap.read()
        if not ret:
            break
        res = det.detect(frame)
        if i == 150: # frame 3550
            lead = res['lead']
            lanes = res['lanes']
            left = lanes['left_near']
            right = lanes['right_near']
            plan = res['plan']

            d = lead['dRel']
            idx = np.searchsorted(det.X_IDXS, d)
            idx = max(1, min(idx, len(det.X_IDXS) - 1))
            ratio = (d - det.X_IDXS[idx - 1]) / max(det.X_IDXS[idx] - det.X_IDXS[idx - 1], 1e-4)

            l_bound = float(left['y'][idx - 1] * (1 - ratio) + left['y'][idx] * ratio)
            r_bound = float(right['y'][idx - 1] * (1 - ratio) + right['y'][idx] * ratio)

            plan_y = float(np.interp(d, plan['x'], plan['y']))

            print("--- Frame 3550 Exact State ---")
            print(f"Lead: dRel = {d:.2f} m, yRel = {lead['yRel']:+.2f} m")
            print(f"Left lane prob: {left['prob']:.3f}, Right lane prob: {right['prob']:.3f}")
            print(f"Left lane y at dRel: {l_bound:+.2f} m")
            print(f"Right lane y at dRel: {r_bound:+.2f} m")
            print(f"Tolerance check: {l_bound - 0.35:+.2f} <= {lead['yRel']:+.2f} <= {r_bound + 0.35:+.2f}")
            print(f"In bounds: {(l_bound - 0.35) <= lead['yRel'] <= (r_bound + 0.35)}")
            print(f"Plan y at dRel: {plan_y:+.2f} m")
            print(f"Deviation from Plan: {lead['yRel'] - plan_y:+.2f} m")
    cap.release()

if __name__ == '__main__':
    run()
