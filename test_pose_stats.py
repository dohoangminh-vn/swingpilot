import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

cap = cv2.VideoCapture('ct1.mp4')
det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=0.0, initial_yaw_deg=0.0)

print(f"{'Frame':>5} | {'Speed':>6} | {'vx':>6} | {'vy':>6} | {'vz':>6} | {'PitchObs':>8} | {'YawObs':>8}")
print("-" * 65)

pitches = []
yaws = []

for f in range(400):
    ret, frame = cap.read()
    if not ret:
        break
    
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
    
    pose = outputs[0, det.POSE_IDX : det.POSE_IDX + 6]
    vx, vy, vz = pose[0], pose[1], pose[2]
    w_roll, w_pitch, w_yaw = pose[3], pose[4], pose[5]
    
    speed_kmh = vx * 3.6
    
    if vx > 5.0 and abs(w_yaw) < 0.05:
        # Elevation angle of translation vector in camera frame:
        # vz is positive downward in camera frame, so pitch = -arctan2(vz, vx)
        pitch_obs = float(np.degrees(-np.arctan2(vz, vx)))
        yaw_obs = float(np.degrees(np.arctan2(vy, vx)))
        pitches.append(pitch_obs)
        yaws.append(yaw_obs)
        if f % 20 == 0:
            print(f"{f:5d} | {speed_kmh:5.1f} | {vx:6.2f} | {vy:6.2f} | {vz:6.2f} | {pitch_obs:+8.2f}° | {yaw_obs:+8.2f}°")

cap.release()
print("-" * 65)
print(f"Median Pitch: {np.median(pitches):+.2f}°, Mean: {np.mean(pitches):+.2f}°")
print(f"Median Yaw:   {np.median(yaws):+.2f}°, Mean: {np.mean(yaws):+.2f}°")
