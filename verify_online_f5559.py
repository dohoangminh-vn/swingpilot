import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from test_calib_residual import OnlineCalibratorResidual

cap = cv2.VideoCapture('highway_hanoi.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 5300) # Start 260 frames before 5559

det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=0.0, initial_yaw_deg=0.0)
calib = OnlineCalibratorResidual(initial_pitch_deg=0.0, initial_yaw_deg=0.0)

for f in range(5300, 5570):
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
    lanes = det._parse_lanes(outputs[0])
    
    updated = calib.update(pose, lanes, det.X_IDXS)
    if updated and calib.calib_frames % 2 == 0:
        det.pitch_rad = calib.pitch_rad
        det.yaw_rad = calib.yaw_rad
        det._update_warp_matrices(det.last_frame_w, det.last_frame_h)
        
    if f in [5550, 5555, 5559, 5565]:
        lead = det._parse_lead(outputs[0])
        plan = det._parse_plan(outputs[0])
        det._evaluate_lane_membership(lead, lanes, plan)
        p_deg = np.degrees(calib.pitch_rad)
        y_deg = np.degrees(calib.yaw_rad)
        print(f"\n--- Frame {f} | Calib Pitch: {p_deg:+.2f}°, Yaw: {y_deg:+.2f}° ---")
        print(f"  Lead: d={lead['dRel']:.1f}m, y={lead['yRel']:+.2f}m, v={lead['vRel']:.1f}m/s, prob={lead['prob']:.2f}, same_lane={lead['is_same_lane']}")
            
        # Also render and save the image at 5559
        if f == 5559:
            from demo import draw_flowpilot_ui, HighwaySafetyAdviser
            adviser = HighwaySafetyAdviser()
            adviser.sound_player.set_mute(True)
            res = {
                'lead': lead,
                'lanes': lanes,
                'plan': plan,
                'ego_speed_kmh': 70.0,
                'calibration': {'pitch_deg': p_deg, 'yaw_deg': y_deg, 'calibrated': True}
            }
            safety_state = adviser.update(70.0, lead)
            annotated = draw_flowpilot_ui(frame, res, det, 30.0, show_sidebar=True, show_lanes=True, safety_state=safety_state)
            cv2.imwrite("autocalib_f5559.jpg", annotated)
            print("Saved autocalib_f5559.jpg!")

cap.release()
