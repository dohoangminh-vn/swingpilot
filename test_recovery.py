import cv2
from lead_detector import FlowpilotLeadDetector

def test():
    img = cv2.imread('hanoi_sampled_f4000.jpg')
    tunnel = cv2.imread('hanoi_raw_f1200.jpg')
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

    # Poison with 50 tunnel frames
    for _ in range(50):
        det.detect(tunnel.copy())

    # Reset state
    det.reset_state()

    # Run highway frame 4000 for 5 frames
    for i in range(5):
        res = det.detect(img.copy())
        lp = res['lanes']['left_near']['prob']
        rp = res['lanes']['right_near']['prob']
        print(f"Frame {i+1} after reset: L_prob = {lp:.3f}, R_prob = {rp:.3f}")

if __name__ == '__main__':
    test()
