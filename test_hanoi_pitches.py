import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui

def test_negative():
    img = cv2.imread('hanoi_sampled_f4000.jpg')
    pitches = [-3.5, -4.5, -5.5, -6.5, -7.5]
    print(f"{'Pitch':>7} | {'L_prob':>7} | {'R_prob':>7} | {'Horizon_Y':>9} | {'Ground_PT':>12}")
    print("-" * 55)
    for p in pitches:
        det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=p)
        res = det.detect(img.copy())
        
        # Check horizon y (projection of point at x=1000m, y=0, z=0)
        p_hz = det.project_point(1000.0, 0.0, det.cam_height)
        hz_y = p_hz[1] if p_hz else None
        
        lead = res['lead']
        gpt = det.project_point(lead['dRel'], lead['yRel'], det.cam_height) if lead['valid'] else None
        
        lp = res['lanes']['left_near']['prob']
        rp = res['lanes']['right_near']['prob']
        print(f"{p:+7.1f} | {lp:7.3f} | {rp:7.3f} | {str(hz_y):>9} | {str(gpt):>12}")
        
        ui = draw_flowpilot_ui(img.copy(), res, det, fps=25.0, show_sidebar=True)
        cv2.imwrite(f'test_negative_p{p:+.1f}.jpg', ui)

    print("\n--- Testing Frame 9000 ---")
    img9 = cv2.imread('hanoi_sampled_f9000.jpg')
    print(f"{'Pitch':>7} | {'L_prob':>7} | {'R_prob':>7} | {'Horizon_Y':>9} | {'Lead':>5} | {'dRel':>6} | {'Ground_PT':>12}")
    print("-" * 65)
    for p in pitches:
        det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=p)
        res = det.detect(img9.copy())
        p_hz = det.project_point(1000.0, 0.0, det.cam_height)
        hz_y = p_hz[1] if p_hz else None
        lead = res['lead']
        gpt = det.project_point(lead['dRel'], lead['yRel'], det.cam_height) if lead['valid'] else None
        lp = res['lanes']['left_near']['prob']
        rp = res['lanes']['right_near']['prob']
        print(f"{p:+7.1f} | {lp:7.3f} | {rp:7.3f} | {str(hz_y):>9} | {str(lead['valid']):>5} | {lead['dRel']:6.1f} | {str(gpt):>12}")
        ui = draw_flowpilot_ui(img9.copy(), res, det, fps=25.0, show_sidebar=True)
        cv2.imwrite(f'test_f9000_p{p:+.1f}.jpg', ui)

if __name__ == '__main__':
    test_negative()
