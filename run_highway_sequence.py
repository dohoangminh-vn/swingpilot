import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui
from safety_adviser import HighwaySafetyAdviser

def run_seq():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    start_frame = 8900
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True)

    frames_to_run = 60 # 2 seconds of continuous highway
    for i in range(frames_to_run):
        ret, frame = cap.read()
        if not ret:
            break
        res = det.detect(frame)
        st = adviser.update(res['ego_speed_kmh'], res['lead'])
        curr_frame_idx = start_frame + i
        if i in [0, 15, 30, 45, 59]:
            ui = draw_flowpilot_ui(frame.copy(), res, det, fps=25.0, show_sidebar=True, safety_state=st)
            cv2.imwrite(f'hanoi_highway_run_f{curr_frame_idx}.jpg', ui)
            lead = res['lead']
            print(f"Frame {curr_frame_idx}: Speed={res['ego_speed_kmh']:.1f} km/h, Pitch={res['calibration']['pitch_deg']:+.1f}, Lead={lead['valid']}, dRel={lead['dRel']:.1f}m, ttc={lead['ttc']:.1f}s, L_prob={res['lanes']['left_near']['prob']:.2f}, R_prob={res['lanes']['right_near']['prob']:.2f}")

    cap.release()
    print("Continuous highway run test complete!")

if __name__ == '__main__':
    run_seq()
