import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

def test():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

    print(f"{'Frame':>5} | {'dRel':>5} | {'yRel':>6} | {'Plan_Y':>7} | {'Offset':>7} | {'InPath':>7} | {'OldSame':>7}")
    print("-" * 55)
    for f in range(3400, 5001, 100):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if not ret:
            break
        res = det.detect(frame)
        lead = res['lead']
        plan = res['plan']
        if lead['valid']:
            d = lead['dRel']
            plan_y = float(np.interp(d, plan['x'], plan['y']))
            offset = lead['yRel'] - plan_y
            in_path = abs(offset) <= 1.35
            print(f"{f:5d} | {d:5.1f} | {lead['yRel']:+6.2f} | {plan_y:+7.2f} | {offset:+7.2f} | {str(in_path):>7} | {str(lead['is_same_lane']):>7}")
    for f in [3600, 3800, 4000, 4100]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if ret:
            res = det.detect(frame)
            lead = res['lead']
            print(f"Render Frame {f}: valid={lead['valid']}, dRel={lead['dRel']:.1f}, yRel={lead['yRel']:+.2f}, same={lead['is_same_lane']}")
            from demo import draw_flowpilot_ui
            ui = draw_flowpilot_ui(frame.copy(), res, det, fps=25.0, show_sidebar=True)
            cv2.imwrite(f'lead_check_f{f}.jpg', ui)
    cap.release()

if __name__ == '__main__':
    test()
