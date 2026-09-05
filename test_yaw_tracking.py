import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui

def test_yaw_range():
    for yaw in [0.0, 5.0, 5.5]:
        cap = cv2.VideoCapture('highway_hanoi.mp4')
        cap.set(cv2.CAP_PROP_POS_FRAMES, 5500)
        det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5, initial_yaw_deg=yaw)
        
        leads_detected = []
        for f in range(5500, 5650):
            ret, frame = cap.read()
            if not ret:
                break
            res = det.detect(frame)
            lead = res['lead']
            if lead['valid']:
                leads_detected.append((f, lead['dRel'], lead['yRel'], lead['is_same_lane']))
                
        cap.release()
        
        same_count = sum(1 for x in leads_detected if x[3])
        avg_d = np.mean([x[1] for x in leads_detected]) if leads_detected else 0
        print(f"Yaw = {yaw:+.1f} deg:")
        print(f"  Total frames with lead: {len(leads_detected)}")
        print(f"  Same lane frames: {same_count}")
        print(f"  Average distance: {avg_d:.1f} m")
        # Sample frames around 5550-5600
        samples = [x for x in leads_detected if x[0] in [5520, 5550, 5559, 5580, 5610]]
        for s in samples:
            target = "TRUCK (Ego Lane)" if s[1] > 18.0 else "CAR (Left Lane)"
            print(f"    F{s[0]}: dist={s[1]:.1f}m, yRel={s[2]:+.2f}m, same_lane={s[3]} -> Target: {target}")

if __name__ == '__main__':
    test_yaw_range()
