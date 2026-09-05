import cv2
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui

def test_highway_entry():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    start_frame = 2200
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

    print(f"Testing highway cruising from frame {start_frame}:")
    print(f"{'Frame':>5} | {'Speed':>5} | {'L_prob':>6} | {'R_prob':>6} | {'Lead':>5} | {'dRel':>5}")
    print("-" * 45)
    for i in range(120):
        ret, frame = cap.read()
        if not ret:
            break
        res = det.detect(frame)
        f_idx = start_frame + i
        if i % 15 == 0:
            lead = res['lead']
            lp = res['lanes']['left_near']['prob']
            rp = res['lanes']['right_near']['prob']
            print(f"{f_idx:5d} | {res['ego_speed_kmh']:5.1f} | {lp:6.2f} | {rp:6.2f} | {str(lead['valid']):>5} | {lead['dRel']:5.1f}")
            ui = draw_flowpilot_ui(frame.copy(), res, det, fps=25.0, show_sidebar=True)
            cv2.imwrite(f'hanoi_cruising_f{f_idx}.jpg', ui)
    cap.release()

if __name__ == '__main__':
    test_highway_entry()
