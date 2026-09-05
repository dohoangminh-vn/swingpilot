import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui

def track_continuous():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    start_frame = 3400
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

    print("Running continuously from frame 3400 to 4200:")
    print(f"{'Frame':>5} | {'dRel':>5} | {'yRel':>6} | {'Plan_Y':>7} | {'DevPath':>8} | {'SameLane':>8} | {'L_prob':>6} | {'R_prob':>6}")
    print("-" * 75)

    for i in range(800): # ~26 seconds (from 113s to 140s)
        ret, frame = cap.read()
        if not ret:
            break
        f_idx = start_frame + i
        res = det.detect(frame)
        lead = res['lead']
        plan = res['plan']
        lanes = res['lanes']

        if i % 30 == 0:
            if lead['valid']:
                d = lead['dRel']
                plan_y = float(np.interp(d, plan['x'], plan['y']))
                dev = lead['yRel'] - plan_y
                print(f"{f_idx:5d} | {d:5.1f} | {lead['yRel']:+6.2f} | {plan_y:+7.2f} | {dev:+8.2f} | {str(lead['is_same_lane']):>8} | {lanes['left_near']['prob']:6.2f} | {lanes['right_near']['prob']:6.2f}")
                # Save snapshot
                ui = draw_flowpilot_ui(frame.copy(), res, det, fps=25.0, show_sidebar=True)
                cv2.imwrite(f'cont_f{f_idx}.jpg', ui)
            else:
                print(f"{f_idx:5d} |  None |   None |    None |     None |    False | {lanes['left_near']['prob']:6.2f} | {lanes['right_near']['prob']:6.2f}")

    cap.release()

if __name__ == '__main__':
    track_continuous()
