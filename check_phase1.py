import cv2
from lead_detector import FlowpilotLeadDetector

def test_phase1():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

    print("Checking Frames 2000 to 6000:")
    print(f"{'Frame':>5} | {'Sec':>5} | {'Speed':>5} | {'L_prob':>6} | {'R_prob':>6} | {'Lead':>5} | {'dRel':>5}")
    print("-" * 50)
    for f in range(2000, 6001, 250):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if not ret:
            break
        res = det.detect(frame)
        lp = res['lanes']['left_near']['prob']
        rp = res['lanes']['right_near']['prob']
        lead = res['lead']
        speed = res['ego_speed_kmh']
        print(f"{f:5d} | {f/30:5.1f} | {speed:5.1f} | {lp:6.2f} | {rp:6.2f} | {str(lead['valid']):>5} | {lead['dRel']:5.1f}")
    cap.release()

if __name__ == '__main__':
    test_phase1()
