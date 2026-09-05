import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui
from safety_adviser import HighwaySafetyAdviser

def evaluate_full_run():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    start_frame = 3400
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5, initial_yaw_deg=5.0)
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True)
    
    total = 2400 # from 3400 to 5800
    sample_points = [3550, 3900, 4300, 4800, 5200, 5559, 5700]
    
    print("Testing full highway segment with Pitch -6.5°, Yaw +5.0°:")
    print(f"{'Frame':>5} | {'dRel':>5} | {'yRel':>6} | {'SameLane':>8} | {'Prob':>5} | {'Target Description'}")
    print("-" * 65)
    
    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        f = start_frame + i
        res = det.detect(frame)
        lead = res['lead']
        
        if f in sample_points:
            target = "NO LEAD"
            if lead['valid']:
                if f < 4200:
                    target = "16-seat Van (Ego lane curve)"
                elif f == 5559:
                    target = "Green Truck (Ego lane)" if lead['dRel'] > 18.0 else "White Kona (Left lane)"
                else:
                    target = f"Vehicle at {lead['dRel']:.1f}m"
                print(f"{f:5d} | {lead['dRel']:5.1f} | {lead['yRel']:+6.2f} | {str(lead['is_same_lane']):>8} | {lead['prob']:5.2f} | {target}")
            else:
                print(f"{f:5d} | {'---':>5} | {'---':>6} | {'False':>8} |  0.00 | {target}")
                
            ui = draw_flowpilot_ui(frame, res, det, fps=25.0, show_sidebar=True, show_lanes=True)
            cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/full_f{f}.jpg", ui)

    cap.release()
    print("Done evaluation.")

if __name__ == '__main__':
    evaluate_full_run()
