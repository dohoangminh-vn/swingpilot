import cv2
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui
from safety_adviser import HighwaySafetyAdviser

def test_straight_highway():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    start_frame = 3400
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True)

    print(f"Testing straight highway cruising from frame {start_frame} (113s):")
    print(f"{'Frame':>5} | {'Speed':>5} | {'L_prob':>6} | {'R_prob':>6} | {'Lead':>5} | {'dRel':>5} | {'TTC':>5}")
    print("-" * 55)
    for i in range(150):
        ret, frame = cap.read()
        if not ret:
            break
        res = det.detect(frame)
        st = adviser.update(res['ego_speed_kmh'], res['lead'])
        f_idx = start_frame + i
        if i % 25 == 0:
            lead = res['lead']
            lp = res['lanes']['left_near']['prob']
            rp = res['lanes']['right_near']['prob']
            ttc_str = f"{lead['ttc']:.1f}" if lead['ttc'] < 100 else "inf"
            print(f"{f_idx:5d} | {res['ego_speed_kmh']:5.1f} | {lp:6.2f} | {rp:6.2f} | {str(lead['valid']):>5} | {lead['dRel']:5.1f} | {ttc_str:>5}")
            ui = draw_flowpilot_ui(frame.copy(), res, det, fps=25.0, show_sidebar=True, safety_state=st)
            cv2.imwrite(f'hanoi_straight_f{f_idx}.jpg', ui)
    cap.release()

if __name__ == '__main__':
    test_straight_highway()
