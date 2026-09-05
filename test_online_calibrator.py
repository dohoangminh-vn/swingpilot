import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

class OnlineCalibrator:
    """
    Autonomous Continuous Online Calibrator inspired by openpilot calibd:
    Extracts mounting pitch and yaw from visual odometry motion vectors
    and lane geometry, converging smoothly within seconds on any video or live camera.
    """
    def __init__(self, initial_pitch_deg=-3.5, initial_yaw_deg=0.0):
        self.pitch_rad = np.radians(initial_pitch_deg)
        self.yaw_rad = np.radians(initial_yaw_deg)
        self.calib_frames = 0
        self.total_frames = 0
        self.status = "CALIBRATING"
        
    def update(self, pose, lanes, x_idxs):
        self.total_frames += 1
        vx, vy, vz = pose[0], pose[1], pose[2]
        w_roll, w_pitch, w_yaw = pose[3], pose[4], pose[5]
        speed_kmh = max(0.0, vx * 3.6)
        
        # Only calibrate when vehicle is driving forward straight
        if speed_kmh < 15.0 or abs(w_yaw) > 0.04 or vx < 3.0:
            return False
            
        # 1. Visual odometry motion vector observation:
        # Direction of instantaneous travel in camera frame
        p_obs = -np.arctan2(vz, vx)
        y_obs_motion = np.arctan2(vy, vx)
        
        # 2. Lane geometry observation:
        left = lanes['left_near']
        right = lanes['right_near']
        y_obs_lane = None
        if left['prob'] > 0.40 and right['prob'] > 0.40:
            idx_far = 14   # ~31.7m
            idx_near = 4   # ~3.0m
            dx = x_idxs[idx_far] - x_idxs[idx_near]
            y_mid_far = (left['y'][idx_far] + right['y'][idx_far]) / 2.0
            y_mid_near = (left['y'][idx_near] + right['y'][idx_near]) / 2.0
            dy = y_mid_far - y_mid_near
            
            # Curvature guard: only use lane yaw on straight stretches
            if abs(dy) <= 0.35:
                y_obs_lane = np.arctan2(dy, dx)
                
        # Fused yaw observation: prefer lane when available and straight, else motion
        if y_obs_lane is not None:
            y_obs = 0.70 * y_obs_lane + 0.30 * y_obs_motion
        else:
            y_obs = y_obs_motion
            
        # Adaptive learning rate (Fast warm-up in first 100 updates, smooth tracking thereafter)
        if self.calib_frames < 80:
            alpha = 0.08
        else:
            alpha = 0.008
            
        # Clip max update step to prevent anomalous frames from kicking calibration
        p_step = float(np.clip(p_obs - self.pitch_rad, -0.04, 0.04))
        y_step = float(np.clip(y_obs - self.yaw_rad, -0.04, 0.04))
        
        self.pitch_rad += alpha * p_step
        self.yaw_rad += alpha * y_step
        self.calib_frames += 1
        
        if self.calib_frames >= 50:
            self.status = "CALIBRATED"
        else:
            pct = int(min(100, (self.calib_frames / 50.0) * 100))
            self.status = f"CALIBRATING ({pct}%)"
            
        return True

def test_video(video_path, start_frame=0, num_frames=300):
    print(f"\n=======================================================")
    print(f"Testing Online Calibrator on: {video_path}")
    print(f"Starting from ZERO prior knowledge: Pitch=0.0°, Yaw=0.0°")
    print(f"=======================================================")
    
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=0.0, initial_yaw_deg=0.0)
    calib = OnlineCalibrator(initial_pitch_deg=0.0, initial_yaw_deg=0.0)
    
    for f in range(num_frames):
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
        
        # Keep detector warp matrices in sync with live calibration:
        if updated and calib.calib_frames % 5 == 0:
            det.pitch_rad = calib.pitch_rad
            det.yaw_rad = calib.yaw_rad
            if det.last_frame_w > 0:
                det._update_warp_matrices(det.last_frame_w, det.last_frame_h)
                
        if f % 30 == 0 or f == num_frames - 1:
            p_deg = np.degrees(calib.pitch_rad)
            y_deg = np.degrees(calib.yaw_rad)
            print(f"Frame {f:4d} | Updates: {calib.calib_frames:3d} | Status: {calib.status:16s} | Pitch: {p_deg:+5.2f}° | Yaw: {y_deg:+5.2f}°")
            
    cap.release()

if __name__ == '__main__':
    test_video("ct1.mp4", start_frame=100, num_frames=300)
    test_video("highway_hanoi.mp4", start_frame=3400, num_frames=300)
