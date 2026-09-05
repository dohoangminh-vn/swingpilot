import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

cap = cv2.VideoCapture('vd_highway.mp4')
detector = FlowpilotLeadDetector()

for i in range(120):
    ret, frame = cap.read()
    if not ret:
        break
    res = detector.detect(frame)
    if i % 10 == 0:
        l = res['lanes']['left_near']
        r = res['lanes']['right_near']
        p_deg = np.degrees(detector.pitch_rad)
        y_deg = np.degrees(detector.yaw_rad)
        lz5, rz5 = l['z'][5], r['z'][5]
        lz17, rz17 = l['z'][17], r['z'][17]
        print(f"Frame {i:03d}: Pitch={p_deg:+.3f} deg, Yaw={y_deg:+.3f} deg | "
              f"z[5m]=({lz5:.3f}, {rz5:.3f}), z[48m]=({lz17:.3f}, {rz17:.3f})")

cap.release()
