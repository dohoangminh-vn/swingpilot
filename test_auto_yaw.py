import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

# Let's test online calibration adaptation from frame 3400 to 5550 starting from yaw = 0.0
cap = cv2.VideoCapture('highway_hanoi.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 3400)

det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5, initial_yaw_deg=0.0)

# Modify update_calibration parameters on det:
det.calib_alpha = 0.03

yaw_history = []
for f in range(3400, 5560):
    ret, frame = cap.read()
    if not ret:
        break
    
    # We test our proposed auto-calibration logic:
    curr_tensor, model_view = det.preprocess(frame)
    if det.prev_frame_tensor is None:
        det.prev_frame_tensor = curr_tensor
    input_imgs = np.concatenate([det.prev_frame_tensor, curr_tensor], axis=0)[np.newaxis, ...]
    det.prev_frame_tensor = curr_tensor
    
    outputs = det.session.run(None, {
        'input_imgs': input_imgs,
        'desire': det.desire,
        'traffic_convention': det.traffic_convention,
        'initial_state': det.state
    })[0]
    det.state = outputs[:, det.OUTPUT_SIZE:det.TOTAL_OUTPUT_SIZE]
    lanes = det._parse_lanes(outputs[0])
    
    # Improved online calibration:
    left = lanes['left_near']
    right = lanes['right_near']
    if left['prob'] > 0.40 and right['prob'] > 0.40:
        idx_far = 14   # ~31.7m
        idx_near = 4   # ~3.0m
        dx = det.X_IDXS[idx_far] - det.X_IDXS[idx_near]
        y_mid_far = (left['y'][idx_far] + right['y'][idx_far]) / 2.0
        y_mid_near = (left['y'][idx_near] + right['y'][idx_near]) / 2.0
        dy = y_mid_far - y_mid_near
        
        # Check lane width validity
        w_near = right['y'][idx_near] - left['y'][idx_near]
        w_far = right['y'][idx_far] - left['y'][idx_far]
        if 2.5 <= w_near <= 4.8 and 2.5 <= w_far <= 4.8:
            # Straight stretch check (curvature is minimal)
            # Yaw offset is arctan2(y_mid_near, x_near) or arctan2(dy, dx)
            # In camera frame, if camera is yawed by theta, the vanishing line of the lane center
            # has offset yaw_obs = dy / dx:
            yaw_obs = float(np.clip(np.arctan2(dy, dx), -0.15, 0.15))
            det.yaw_rad = (1.0 - det.calib_alpha) * det.yaw_rad + det.calib_alpha * yaw_obs
            det.calib_frames += 1
            if det.calib_frames % 5 == 0 and det.last_frame_w > 0:
                det._update_warp_matrices(det.last_frame_w, det.last_frame_h)
                
    if f % 200 == 0 or f == 5559:
        print(f"F{f:5d}: Yaw={np.degrees(det.yaw_rad):+5.2f} deg, calib_frames={det.calib_frames}")

cap.release()
print("Done auto-calib test.")
