import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

def inspect_curve_and_lead():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    start_frame = 3400
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

    print(f"{'Frame':>5} | {'dRel':>5} | {'yRel':>6} | {'Path_Y@dRel':>11} | {'OffsetToPath':>12} | {'SameLane':>8} | {'YawDeg':>7}")
    print("-" * 75)

    for i in range(120):
        ret, frame = cap.read()
        if not ret:
            break
        f_idx = start_frame + i
        res = det.detect(frame)
        lead = res['lead']
        plan = res['plan']
        calib = res['calibration']

        if i % 10 == 0:
            if lead['valid']:
                d = lead['dRel']
                # Interpolate planned path y at distance d
                plan_y = float(np.interp(d, plan['x'], plan['y']))
                offset_to_path = lead['yRel'] - plan_y
                print(f"{f_idx:5d} | {d:5.1f} | {lead['yRel']:+6.2f} | {plan_y:+11.2f} | {offset_to_path:+12.2f} | {str(lead['is_same_lane']):>8} | {calib['yaw_deg']:+7.2f}")
            else:
                print(f"{f_idx:5d} |   None |   None |        None |         None |    False | {calib['yaw_deg']:+7.2f}")

    cap.release()

if __name__ == '__main__':
    inspect_curve_and_lead()
