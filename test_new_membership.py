import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

def compare_membership_methods():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    start_frame = 3400
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

    print("Evaluating 800 frames (from 3400 to 4200):")
    print(f"{'Frame':>5} | {'dRel':>5} | {'yRel':>6} | {'Plan_Y':>7} | {'DevPath':>8} | {'OldSame':>8} | {'NewSame':>8}")
    print("-" * 65)

    old_same_count = 0
    new_same_count = 0
    total_lead_frames = 0

    for i in range(800):
        ret, frame = cap.read()
        if not ret:
            break
        f_idx = start_frame + i
        res = det.detect(frame)
        lead = res['lead']
        plan = res['plan']
        lanes = res['lanes']

        if lead['valid']:
            total_lead_frames += 1
            d = lead['dRel']
            plan_y = float(np.interp(d, plan['x'], plan['y']))
            dev = lead['yRel'] - plan_y
            
            # New path-aware membership logic:
            # 1. Primary check: deviation from planned path
            is_in_path = abs(dev) <= 1.35
            
            # 2. Secondary check: lane boundaries if width is reasonable
            left = lanes['left_near']
            right = lanes['right_near']
            idx = np.searchsorted(det.X_IDXS, d)
            idx = max(1, min(idx, len(det.X_IDXS) - 1))
            ratio = (d - det.X_IDXS[idx - 1]) / max(det.X_IDXS[idx] - det.X_IDXS[idx - 1], 1e-4)
            l_b = float(left['y'][idx - 1] * (1 - ratio) + left['y'][idx] * ratio)
            r_b = float(right['y'][idx - 1] * (1 - ratio) + right['y'][idx] * ratio)
            
            # A valid lane should have right > left and width between 2.5m and 5.0m
            lane_w = r_b - l_b
            if left['prob'] > 0.40 and right['prob'] > 0.40 and 2.5 <= lane_w <= 5.0:
                is_in_lane = (l_b - 0.20) <= lead['yRel'] <= (r_b + 0.20)
                new_same = is_in_path or is_in_lane
            else:
                new_same = is_in_path

            if lead['is_same_lane']:
                old_same_count += 1
            if new_same:
                new_same_count += 1

            if i % 40 == 0:
                print(f"{f_idx:5d} | {d:5.1f} | {lead['yRel']:+6.2f} | {plan_y:+7.2f} | {dev:+8.2f} | {str(lead['is_same_lane']):>8} | {str(new_same):>8}")

    cap.release()
    print("-" * 65)
    print(f"Total frames with lead: {total_lead_frames}")
    print(f"Old logic same_lane frames: {old_same_count} ({old_same_count/max(1, total_lead_frames)*100:.1f}%)")
    print(f"New logic same_lane frames: {new_same_count} ({new_same_count/max(1, total_lead_frames)*100:.1f}%)")

if __name__ == '__main__':
    compare_membership_methods()
