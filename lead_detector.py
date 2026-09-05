"""
Production-Grade Flowpilot ADAS Vision Pipeline
Replicates the authentic Flowpilot / Openpilot homography perspective warp pipeline:
- Proper camera matrix K scaled to video resolution
- Calib-to-Model transformation matrix (calib_from_model)
- Perspective warp (warpPerspective) directly to 512x256 model view
- Exact mathematical inverse projection from 3D road coordinates to camera pixels
- Accurate ego vehicle velocity (km/h) from model visual odometry

Dependencies:
    - numpy
    - opencv-python
    - onnxruntime
"""

import os
import cv2
import numpy as np
import onnxruntime as ort

def rot_from_euler(roll, pitch, yaw):
    """Computes 3x3 rotation matrix using Openpilot Tait-Bryan ZYX convention: Rz(yaw) * Ry(pitch) * Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)

def get_view_frame_from_road_frame(roll, pitch, yaw, height):
    view_frame_from_device_frame = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0]
    ], dtype=np.float32)
    device_from_road = rot_from_euler(roll, pitch, yaw).dot(np.diag([1.0, -1.0, -1.0]).astype(np.float32))
    view_from_road = view_frame_from_device_frame.dot(device_from_road)
    return np.hstack((view_from_road, [[0.0], [height], [0.0]]))

def get_camera_frame_from_medmodel(camera_intrinsics, roll, pitch, yaw, height):
    medmodel_intrinsics = np.array([
        [910.0, 0.0, 256.0],
        [0.0, 910.0, 47.6],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)
    medmodel_frame_from_road_frame = np.dot(medmodel_intrinsics,
        get_view_frame_from_road_frame(0.0, 0.0, 0.0, height))
    camera_frame_from_road_frame = np.dot(camera_intrinsics,
        get_view_frame_from_road_frame(roll, pitch, yaw, height))
    camera_frame_from_ground = camera_frame_from_road_frame[:, (0, 1, 3)]
    medmodel_frame_from_ground = medmodel_frame_from_road_frame[:, (0, 1, 3)]
    ground_from_medmodel_frame = np.linalg.inv(medmodel_frame_from_ground)
    return np.dot(camera_frame_from_ground, ground_from_medmodel_frame)

class OnlineCalibrator:
    """
    Autonomous Continuous Online Calibrator (inspired by openpilot calibd):
    Extracts mounting pitch and yaw from visual odometry motion vectors
    and lane vanishing geometry, continuously updating the calibration matrix
    to compensate for phone/camera mount angle, vibration, or road gradient.
    """
    def __init__(self, initial_pitch_deg=-3.5, initial_yaw_deg=0.0):
        self.pitch_rad = np.radians(initial_pitch_deg)
        self.yaw_rad = np.radians(initial_yaw_deg)
        self.calib_frames = 0
        self.total_frames = 0
        self.status = "CALIBRATING (0%)"
        self.is_calibrated = False
        
    def reset(self, pitch_deg=None, yaw_deg=None):
        if pitch_deg is not None:
            self.pitch_rad = np.radians(pitch_deg)
        if yaw_deg is not None:
            self.yaw_rad = np.radians(yaw_deg)
        self.calib_frames = 0
        self.is_calibrated = False
        self.status = "CALIBRATING (0%)"

    def update(self, pose, lanes, x_idxs):
        self.total_frames += 1
        vx, vy, vz = pose[0], pose[1], pose[2]
        w_roll, w_pitch, w_yaw = pose[3], pose[4], pose[5]
        speed_kmh = max(0.0, vx * 3.6)
        
        # Only calibrate when vehicle is driving forward straight at speed (>15 km/h)
        # Avoid corrupting calibration during stops, turns (w_yaw > 0.04), or reverse
        if speed_kmh < 15.0 or abs(w_yaw) > 0.04 or vx < 3.0:
            return False
            
        # 1. Residual pitch error in current warped frame:
        # In the calibrated model frame, vz should be 0.
        # vz > 0 means downward flow in image -> camera pitched up -> needs negative pitch
        e_pitch = -np.arctan2(vz, vx)
        
        # 2. Residual yaw error from visual odometry:
        # vy > 0 means rightward flow in image
        e_yaw_motion = np.arctan2(vy, vx)
        
        # 3. Residual yaw error from lane geometry vanishing line:
        left = lanes['left_near']
        right = lanes['right_near']
        e_yaw_lane = None
        if left['prob'] > 0.40 and right['prob'] > 0.40:
            idx_far = 14   # ~31.7m
            idx_near = 4   # ~3.0m
            dx = x_idxs[idx_far] - x_idxs[idx_near]
            y_mid_far = (left['y'][idx_far] + right['y'][idx_far]) / 2.0
            y_mid_near = (left['y'][idx_near] + right['y'][idx_near]) / 2.0
            dy = y_mid_far - y_mid_near
            
            # Curvature guard: only use lane vanishing angle on straight stretches
            if abs(dy) <= 0.35:
                e_yaw_lane = np.arctan2(dy, dx)
                
        # Fused yaw error: prefer lane vanishing angle on straight roads (70% lane + 30% motion)
        if e_yaw_lane is not None:
            e_yaw = 0.70 * e_yaw_lane + 0.30 * e_yaw_motion
        else:
            e_yaw = e_yaw_motion
            
        # Dual-rate adaptive filter:
        # Fast warm-up in first 60 updates (~2 sec), smooth continuous tracking thereafter
        if self.calib_frames < 60:
            alpha = 0.08
        else:
            alpha = 0.008
            
        # Step clamp to prevent single-frame glitches or bumps from kicking calibration
        p_step = float(np.clip(e_pitch, -0.04, 0.04))
        y_step = float(np.clip(e_yaw, -0.04, 0.04))
        
        self.pitch_rad += alpha * p_step
        self.yaw_rad += alpha * y_step
        self.calib_frames += 1
        
        if self.calib_frames >= 50:
            self.is_calibrated = True
            self.status = "CALIBRATED"
        else:
            pct = int(min(100, (self.calib_frames / 50.0) * 100))
            self.status = f"CALIBRATING ({pct}%)"
            
        return True

class FlowpilotLeadDetector:
    """
    Standalone perception pipeline wrapping Flowpilot / Comma AI supercombo ONNX model
    with authentic perspective warp geometry and calibrated horizon.
    """
    
    MODEL_URL = "https://raw.githubusercontent.com/flowdriveai/flowpilot/master/selfdrive/assets/models/f2/supercombo.onnx"
    
    # Model output slicing contracts (CommonModelF2.java / driving.h)
    PLAN_IDX = 0
    PLAN_MHP_N = 5
    PLAN_MHP_VALS = 15 * 33
    PLAN_MHP_GROUP_SIZE = 2 * PLAN_MHP_VALS + 1
    
    LL_IDX = 4955
    LL_PROB_IDX = 5483
    RE_IDX = 5491
    LEAD_IDX = 5755
    LEAD_PROB_IDX = 6010
    DESIRE_STATE_IDX = 6013
    META_IDX = 6021
    POSE_IDX = 6085
    OUTPUT_SIZE = 6097
    TEMPORAL_SIZE = 512
    TOTAL_OUTPUT_SIZE = 6609
    
    # MHP (Multi-Hypothesis Prediction) parameters for Lead Cars
    LEAD_MHP_N = 5
    LEAD_TRAJ_LEN = 6
    LEAD_PRED_DIM = 4
    LEAD_MHP_SELECTION = 3
    LEAD_MHP_GROUP_SIZE = 51  # 2 * (4 * 6) + 3
    
    # Standard log-spaced longitudinal node coordinates (meters)
    TRAJECTORY_SIZE = 33
    X_IDXS = np.array([
        0.0, 0.1875, 0.75, 1.6875, 3.0, 4.6875, 6.75, 9.1875, 12.0, 15.1875,
        18.75, 22.6875, 27.0, 31.6875, 36.75, 42.1875, 48.0, 54.1875, 60.75,
        67.6875, 75.0, 82.6875, 90.75, 99.1875, 108.0, 117.1875, 126.75,
        136.6875, 147.0, 157.6875, 168.75, 180.1875, 192.0
    ], dtype=np.float32)

    # Comma/Flowpilot normalized model camera intrinsics (medmodel)
    MEDMODEL_FL = 910.0
    MEDMODEL_CX = 256.0
    MEDMODEL_CY = 47.6
    
    # Nominal mounting height of camera (meters above ground)
    NOMINAL_CAMERA_HEIGHT = 1.22

    def __init__(self, model_path="models/supercombo.onnx", use_gpu=False, 
                 initial_pitch_deg=-3.5, initial_yaw_deg=0.0, cam_height=1.22,
                 auto_calib=True):
        self.model_path = model_path
        self.initial_pitch_deg = float(initial_pitch_deg)
        self.initial_yaw_deg = float(initial_yaw_deg)
        self.cam_height = float(cam_height)
        self.auto_calib = bool(auto_calib)
        self._ensure_model()
        
        session_opts = ort.SessionOptions()
        session_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Optimal CPU thread count for physical cores (e.g. 6 on Ryzen 5)
        cpu_cores = os.cpu_count() or 4
        session_opts.intra_op_num_threads = min(6, cpu_cores // 2 if cpu_cores > 4 else cpu_cores)
        
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(self.model_path, sess_options=session_opts, providers=providers)
        
        # Recurrent state buffers (persisted across frames)
        self.state = np.zeros((1, self.TEMPORAL_SIZE), dtype=np.float32)
        self.prev_frame_tensor = None
        self.desire = np.zeros((1, 8), dtype=np.float32)
        self.traffic_convention = np.array([[1.0, 0.0]], dtype=np.float32)  # Right-hand traffic
        
        # Camera extrinsics calibration state (backed by OnlineCalibrator)
        self.calibrator = OnlineCalibrator(self.initial_pitch_deg, self.initial_yaw_deg)
        self.pitch_rad = self.calibrator.pitch_rad
        self.yaw_rad = self.calibrator.yaw_rad
        self.roll_rad = 0.0              # Camera roll
        self.calib_alpha = 0.02          # Damped EMA factor
        self.calib_frames = 0
        self.low_conf_counter = 0
        
        # Coordinate transformation matrices
        self.view_from_device = np.array([
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0]
        ], dtype=np.float32)
        
        self.medmodel_intrinsics = np.array([
            [self.MEDMODEL_FL, 0.0, self.MEDMODEL_CX],
            [0.0, self.MEDMODEL_FL, self.MEDMODEL_CY],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)
        
        # Dynamic camera matrices
        self.last_frame_w = 0
        self.last_frame_h = 0
        self.warp_matrix = np.eye(3, dtype=np.float32)
        self.warp_inv = np.eye(3, dtype=np.float32)
        
        # Filtered ego velocity (km/h)
        self.ego_speed_kmh = 0.0

    def _ensure_model(self):
        """Validates or downloads the supercombo model weight file."""
        if not os.path.exists(self.model_path):
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            print(f"[Flowpilot] Downloading supercombo.onnx (54MB) from upstream repository...")
            import urllib.request
            urllib.request.urlretrieve(self.MODEL_URL, self.model_path)
            print(f"[Flowpilot] Model saved to {self.model_path}")

    @staticmethod
    def _bgr_to_yuv420_tensor(bgr_512x256):
        """
        Transforms a 512x256 BGR image directly to Flowpilot's 6-channel YUV420 tensor:
        - 4 quarter-resolution slices from Y (shape 128x256)
        - 1 U channel (shape 128x256)
        - 1 V channel (shape 128x256)
        Returns: ndarray of shape (6, 128, 256) float32 in range [0.0, 255.0]
        """
        yuv = cv2.cvtColor(bgr_512x256, cv2.COLOR_BGR2YUV_I420)
        H, W = 256, 512
        y = yuv[:H, :W].astype(np.float32)
        u = yuv[H:H + H // 4, :W].reshape(H // 2, W // 2).astype(np.float32)
        v = yuv[H + H // 4:H + H // 2, :W].reshape(H // 2, W // 2).astype(np.float32)
        
        # Subsample Y into 4 spatial quadrants
        y0 = y[0::2, 0::2]
        y1 = y[1::2, 0::2]
        y2 = y[0::2, 1::2]
        y3 = y[1::2, 1::2]
        
        return np.stack([y0, y1, y2, y3, u, v], axis=0)

    _rgb_to_yuv420_tensor = _bgr_to_yuv420_tensor

    def _update_warp_matrices(self, w, h):
        """
        Computes authentic Flowpilot / Openpilot homography warp matrices using
        exact Openpilot get_camera_frame_from_medmodel geometry.
        """
        f_cam = 910.0 * (w / 1280.0)
        K_cam = np.array([
            [f_cam, 0.0, w / 2.0],
            [0.0, f_cam, h / 2.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)
        
        self.warp_matrix = get_camera_frame_from_medmodel(
            K_cam, self.roll_rad, self.pitch_rad, self.yaw_rad, self.cam_height
        )
        self.warp_inv = np.linalg.inv(self.warp_matrix)
        
        self.last_frame_w = w
        self.last_frame_h = h

    def set_pitch(self, pitch_deg):
        """Dynamically adjusts camera pitch in degrees and updates projection matrices."""
        self.pitch_rad = np.radians(pitch_deg)
        if hasattr(self, 'calibrator'):
            self.calibrator.pitch_rad = self.pitch_rad
        if self.last_frame_w > 0:
            self._update_warp_matrices(self.last_frame_w, self.last_frame_h)

    def set_yaw(self, yaw_deg):
        """Dynamically adjusts camera yaw in degrees and updates projection matrices."""
        self.yaw_rad = np.radians(yaw_deg)
        if hasattr(self, 'calibrator'):
            self.calibrator.yaw_rad = self.yaw_rad
        if self.last_frame_w > 0:
            self._update_warp_matrices(self.last_frame_w, self.last_frame_h)

    def reset_calibration(self, pitch_deg=None, yaw_deg=None):
        """Resets online calibration back to initial mounting baseline."""
        p = self.initial_pitch_deg if pitch_deg is None else pitch_deg
        y = self.initial_yaw_deg if yaw_deg is None else yaw_deg
        if hasattr(self, 'calibrator'):
            self.calibrator.reset(p, y)
            self.pitch_rad = self.calibrator.pitch_rad
            self.yaw_rad = self.calibrator.yaw_rad
        else:
            self.pitch_rad = np.radians(p)
            self.yaw_rad = np.radians(y)
        if self.last_frame_w > 0:
            self._update_warp_matrices(self.last_frame_w, self.last_frame_h)

    def preprocess(self, frame_bgr):
        """
        Preprocesses a raw camera frame using authentic Flowpilot perspective warp:
        WarpPerspective with warp_inv converts the camera image into the calibrated
        model perspective (512x256) directly in BGR, avoiding full-resolution color conversion.
        """
        h, w = frame_bgr.shape[:2]
        if w != self.last_frame_w or h != self.last_frame_h:
            self._update_warp_matrices(w, h)
            
        transformed_bgr = cv2.warpPerspective(frame_bgr, self.warp_inv, (512, 256), flags=cv2.INTER_LINEAR)
        return self._bgr_to_yuv420_tensor(transformed_bgr), transformed_bgr

    def reset_state(self):
        """Resets recurrent hidden state between video clips or disconnects."""
        self.state = np.zeros((1, self.TEMPORAL_SIZE), dtype=np.float32)
        self.prev_frame_tensor = None
        self.low_conf_counter = 0
        self.ego_speed_kmh = 0.0
        self.reset_calibration()

    def project_point(self, x, y, z):
        """
        Projects a 3D road point (X: forward, Y: right, Z: down from camera)
        into original 2D canvas pixel coordinates (u, v) using the exact
        inverse of the model warp matrix.
        """
        if x < 0.8:
            return None
            
        # 1. Perspective projection into 512x256 model plane
        u_m = self.MEDMODEL_FL * (y / x) + self.MEDMODEL_CX
        v_m = self.MEDMODEL_FL * (z / x) + self.MEDMODEL_CY
        
        # 2. Homography mapping from model space to camera pixel coordinates
        p_cam = self.warp_matrix @ np.array([u_m, v_m, 1.0], dtype=np.float32)
        if abs(p_cam[2]) < 1e-6:
            return None
            
        u = int(round(p_cam[0] / p_cam[2]))
        v = int(round(p_cam[1] / p_cam[2]))
        
        # Screen bounds check
        if -250 <= u <= self.last_frame_w + 250 and -150 <= v <= self.last_frame_h + 150:
            return (u, v)
        return None

    def project_points(self, x_arr, y_arr, z_arr, min_dist=3.0, max_dist=75.0):
        """Batch-projects 3D nodes into screen coordinates."""
        pts = []
        for x, y, z in zip(x_arr, y_arr, z_arr):
            if x < min_dist or x > max_dist:
                continue
            pt = self.project_point(x, y, z)
            if pt is not None:
                pts.append(pt)
        return pts

    def update_calibration(self, lanes):
        """
        Subtly refines yaw from lane centering while keeping pitch locked to calibrated horizon.
        Prevents curve distortion: only updates online yaw when road is straight.
        """
        left = lanes['left_near']
        right = lanes['right_near']
        
        if left['prob'] > 0.60 and right['prob'] > 0.60:
            idx_far = 15   # ~36 meters
            idx_near = 5   # ~4.5 meters
            
            dx = self.X_IDXS[idx_far] - self.X_IDXS[idx_near]
            y_mid_far = (left['y'][idx_far] + right['y'][idx_far]) / 2.0
            y_mid_near = (left['y'][idx_near] + right['y'][idx_near]) / 2.0
            dy = y_mid_far - y_mid_near
            
            # Curve guard: If dy indicates significant road curvature (> 0.35m between 4.5m and 36m),
            # do not corrupt mounting yaw calibration!
            if abs(dy) <= 0.35:
                yaw_obs = float(np.clip(np.arctan2(dy, dx), -0.04, 0.04))
                self.yaw_rad = (1.0 - self.calib_alpha) * self.yaw_rad + self.calib_alpha * yaw_obs
                self.calib_frames += 1
                
                if self.calib_frames % 10 == 0 and self.last_frame_w > 0:
                    self._update_warp_matrices(self.last_frame_w, self.last_frame_h)

    def get_lead_triangle(self, dist, y_offset, scale=1.4):
        """
        Calculates the 3 vertices of the iconic Flowpilot / openpilot
        lead triangle (chevron pointing down at the vehicle).
        """
        z_tip = self.cam_height - 0.2
        
        p_tip = self.project_point(dist, y_offset, z_tip)
        p_left = self.project_point(dist, y_offset - scale, z_tip - scale * 0.9)
        p_right = self.project_point(dist, y_offset + scale, z_tip - scale * 0.9)
        
        if p_tip and p_left and p_right:
            return {
                'valid': True,
                'tip': p_tip,
                'left': p_left,
                'right': p_right,
                'pts': np.array([p_tip, p_left, p_right], dtype=np.int32)
            }
        return {'valid': False}

    def detect(self, frame_bgr):
        """
        Primary execution entry:
        Processes incoming camera frame -> runs ONNX graph -> parses 3D lanes, path & lead.
        """
        curr_tensor, model_view = self.preprocess(frame_bgr)
        
        if self.prev_frame_tensor is None:
            self.prev_frame_tensor = curr_tensor
            
        input_imgs = np.concatenate([self.prev_frame_tensor, curr_tensor], axis=0)[np.newaxis, ...]
        self.prev_frame_tensor = curr_tensor
        
        # Execute ONNX inference
        outputs = self.session.run(None, {
            'input_imgs': input_imgs,
            'desire': self.desire,
            'traffic_convention': self.traffic_convention,
            'initial_state': self.state
        })[0]
        
        # Continuous recurrent state handoff
        self.state = outputs[:, self.OUTPUT_SIZE:self.TOTAL_OUTPUT_SIZE]
        
        # Decode lanes, path and lead vehicle
        lanes_result = self._parse_lanes(outputs[0])
        plan_result = self._parse_plan(outputs[0])
        lead_result = self._parse_lead(outputs[0])
        
        # Anti-poisoning protection for tunnels / unpainted curves / loop ramps:
        # If lane probabilities are critically low for multiple consecutive frames,
        # apply leaky decay to recurrent hidden state to prevent saturation
        lp = lanes_result['left_near']['prob']
        rp = lanes_result['right_near']['prob']
        if lp < 0.22 and rp < 0.22:
            self.low_conf_counter += 1
            if self.low_conf_counter > 8:
                self.state *= 0.90
        else:
            self.low_conf_counter = 0

        # Autonomous continuous online calibration (pitch from vz, yaw from motion & lane vanishing)
        pose = outputs[0, self.POSE_IDX : self.POSE_IDX + 6]
        if self.auto_calib:
            calib_updated = self.calibrator.update(pose, lanes_result, self.X_IDXS)
            if calib_updated:
                self.pitch_rad = self.calibrator.pitch_rad
                self.yaw_rad = self.calibrator.yaw_rad
                if self.calibrator.calib_frames % 2 == 0 and self.last_frame_w > 0:
                    self._update_warp_matrices(self.last_frame_w, self.last_frame_h)
        else:
            self.update_calibration(lanes_result)
        
        # Re-project lane coordinates with refined calibration
        self._reproject_lanes(lanes_result)
        
        # Adaptive path distance cap to prevent path from shooting over lead cars or horizon
        max_plan_dist = 45.0
        if lead_result['valid'] and lead_result['dRel'] < 55.0:
            max_plan_dist = min(45.0, max(12.0, lead_result['dRel'] - 2.5))
        self._reproject_plan(plan_result, max_dist=max_plan_dist)
        
        # Read accurate ego velocity (m/s) from model visual odometry pose
        vel_x_ms = float(pose[0])
        inst_speed_kmh = max(0.0, vel_x_ms * 3.6)
        if self.ego_speed_kmh == 0.0:
            self.ego_speed_kmh = inst_speed_kmh
        else:
            self.ego_speed_kmh = 0.90 * self.ego_speed_kmh + 0.10 * inst_speed_kmh
            
        # Verify lane membership for the lead vehicle with full path & lane context
        self._evaluate_lane_membership(lead_result, lanes_result, plan_result)
        
        # Compute Time To Collision (TTC)
        if lead_result['valid'] and lead_result['vRel'] < -0.3:
            lead_result['ttc'] = float(lead_result['dRel'] / max(abs(lead_result['vRel']), 1e-3))
        else:
            lead_result['ttc'] = float('inf')
            
        lead_result['triangle'] = self.get_lead_triangle(lead_result['dRel'], lead_result['yRel']) if lead_result['valid'] else {'valid': False}

        calib_info = {
            'pitch_deg': float(np.degrees(self.pitch_rad)),
            'yaw_deg': float(np.degrees(self.yaw_rad)),
            'status': self.calibrator.status if self.auto_calib else "FIXED",
            'calibrated': self.calibrator.is_calibrated if self.auto_calib else True,
            'updates': self.calibrator.calib_frames if self.auto_calib else 0
        }

        return {
            'lead': lead_result,
            'lanes': lanes_result,
            'plan': plan_result,
            'ego_speed_kmh': float(self.ego_speed_kmh),
            'calibration': calib_info,
            'model_view': model_view
        }

    def _parse_lead(self, raw_output):
        """Extracts Lead 0 parameters from model tensor."""
        lead_data = raw_output[self.LEAD_IDX:self.LEAD_PROB_IDX]
        lead_prob_raw = raw_output[self.LEAD_PROB_IDX:self.LEAD_PROB_IDX + 3]
        
        prob = float(1.0 / (1.0 + np.exp(-lead_prob_raw[0])))
        
        t_offset = 0
        best_idx = 0
        max_score = -1e9
        for i in range(self.LEAD_MHP_N):
            score = lead_data[(i + 1) * self.LEAD_MHP_GROUP_SIZE - self.LEAD_MHP_SELECTION + t_offset]
            if score > max_score:
                max_score = score
                best_idx = i
                
        best_lead = lead_data[best_idx * self.LEAD_MHP_GROUP_SIZE : (best_idx + 1) * self.LEAD_MHP_GROUP_SIZE]
        
        d_rel = float(best_lead[0])  # Longitudinal distance (m)
        y_rel = float(best_lead[1])  # Lateral offset (m)
        v_rel = float(best_lead[2])  # Relative velocity (m/s)
        a_rel = float(best_lead[3])  # Relative acceleration (m/s^2)
        d_std = float(np.exp(best_lead[24]))
        
        valid = (prob >= 0.35) and (d_rel > 1.2) and (d_rel < 180.0)
        
        return {
            'valid': valid,
            'prob': prob,
            'dRel': d_rel,
            'yRel': y_rel,
            'vRel': v_rel,
            'aRel': a_rel,
            'dStd': d_std,
            'is_same_lane': False
        }

    def _parse_lanes(self, raw_output):
        """Extracts 4 lane lines and their confidence scores."""
        def sigmoid(x):
            return 1.0 / (1.0 + np.exp(-x))
            
        lane_names = ['left_far', 'left_near', 'right_near', 'right_far']
        lanes = {}
        
        for i, name in enumerate(lane_names):
            prob = float(sigmoid(raw_output[self.LL_PROB_IDX + i * 2 + 1]))
            line_idx = self.LL_IDX + i * self.TRAJECTORY_SIZE * 2
            data = raw_output[line_idx : line_idx + self.TRAJECTORY_SIZE * 2]
            
            y_arr = data[0::2]
            z_arr = data[1::2]
            
            lanes[name] = {
                'prob': prob,
                'x': self.X_IDXS,
                'y': y_arr,
                'z': z_arr,
                'pts_2d': []
            }
            
        return lanes

    def _parse_plan(self, raw_output):
        """Extracts the planned path trajectory (best of 5 hypotheses)."""
        best_idx = 0
        max_score = -1e9
        for i in range(self.PLAN_MHP_N):
            score = raw_output[self.PLAN_IDX + (i + 1) * self.PLAN_MHP_GROUP_SIZE - 1]
            if score > max_score:
                max_score = score
                best_idx = i
                
        plan_data = raw_output[self.PLAN_IDX + best_idx * self.PLAN_MHP_GROUP_SIZE : 
                               self.PLAN_IDX + (best_idx + 1) * self.PLAN_MHP_GROUP_SIZE]
        pos = plan_data[:self.PLAN_MHP_VALS].reshape(33, 15)[:, :3]
        
        return {
            'x': pos[:, 0],
            'y': pos[:, 1],
            'z': pos[:, 2],
            'left_ribbon': [],
            'right_ribbon': []
        }

    def _reproject_lanes(self, lanes):
        """Projects 3D lane lines onto current canvas."""
        for name in ['left_far', 'left_near', 'right_near', 'right_far']:
            lane = lanes[name]
            lane['pts_2d'] = self.project_points(lane['x'], lane['y'], lane['z'], min_dist=3.0, max_dist=60.0)
            
        lanes['left_prob'] = lanes['left_near']['prob']
        lanes['right_prob'] = lanes['right_near']['prob']
        lanes['left_pts'] = lanes['left_near']['pts_2d']
        lanes['right_pts'] = lanes['right_near']['pts_2d']

    def _reproject_plan(self, plan, ribbon_width=1.7, max_dist=45.0):
        """Projects path ribbon (electric blue driving track) onto screen with authentic vehicle width."""
        l_pts = []
        r_pts = []
        for px, py, pz in zip(plan['x'], plan['y'], plan['z']):
            if px < 2.5 or px > max_dist:
                continue
            pt_l = self.project_point(px, py - ribbon_width / 2.0, self.cam_height + pz)
            pt_r = self.project_point(px, py + ribbon_width / 2.0, self.cam_height + pz)
            if pt_l and pt_r:
                l_pts.append(pt_l)
                r_pts.append(pt_r)
        plan['left_ribbon'] = l_pts
        plan['right_ribbon'] = r_pts

    def _evaluate_lane_membership(self, lead, lanes, plan):
        """
        Determines if the lead vehicle is in the ego driving lane.
        Fuses planned driving path trajectory with detected lane boundaries.
        Robust against curved roads, camera yaw/pitch mounting offsets, and unpainted/faded lane markings.
        """
        if not lead['valid']:
            lead['is_same_lane'] = False
            return
            
        d = lead['dRel']
        y_lead = lead['yRel']
        
        # 1. Primary check: Deviation from the vehicle's planned trajectory (Path-Aware Corridor)
        # On curves, the model's planned path curves accurately along the roadway.
        plan_x = plan['x']
        plan_y = plan['y']
        if len(plan_x) >= 2 and d <= plan_x[-1]:
            # Interpolate planned lateral position at lead vehicle's longitudinal distance
            y_path_at_d = float(np.interp(d, plan_x, plan_y))
            path_dev = abs(y_lead - y_path_at_d)
            # Standard highway lane width is ~3.5m - 3.75m. Half-width corridor is ~1.35m.
            is_in_path_corridor = path_dev <= 1.35
        else:
            # Fallback if lead is beyond planned path horizon (> ~45m):
            if len(plan_x) >= 2:
                y_end = float(plan_y[-1])
                is_in_path_corridor = abs(y_lead - y_end) <= 1.50
            else:
                is_in_path_corridor = abs(y_lead) <= 1.60

        # 2. Secondary check & Boundary Rejection Guard:
        left = lanes['left_near']
        right = lanes['right_near']
        is_in_lane_bounds = False
        
        if left['prob'] > 0.35 or right['prob'] > 0.35:
            idx = np.searchsorted(self.X_IDXS, d)
            idx = max(1, min(idx, len(self.X_IDXS) - 1))
            ratio = (d - self.X_IDXS[idx - 1]) / max(self.X_IDXS[idx] - self.X_IDXS[idx - 1], 1e-4)
            
            l_bound = float(left['y'][idx - 1] * (1 - ratio) + left['y'][idx] * ratio)
            r_bound = float(right['y'][idx - 1] * (1 - ratio) + right['y'][idx] * ratio)
            lane_w = r_bound - l_bound
            
            # Boundary Rejection Guard:
            # If a lane divider line is clearly detected between the ego car and the vehicle,
            # the vehicle is definitively in an adjacent lane!
            if left['prob'] > 0.35 and y_lead < (l_bound - 0.15):
                lead['is_same_lane'] = False
                return
            if right['prob'] > 0.35 and y_lead > (r_bound + 0.15):
                lead['is_same_lane'] = False
                return
                
            # Physically plausible lane width: between 2.5m and 5.0m
            if 2.5 <= lane_w <= 5.0 and left['prob'] > 0.40 and right['prob'] > 0.40:
                is_in_lane_bounds = (l_bound - 0.20) <= y_lead <= (r_bound + 0.20)
                lead['is_same_lane'] = bool(is_in_path_corridor and is_in_lane_bounds)
                return

        # 3. Path corridor fallback when lane lines are unpainted or single-sided
        lead['is_same_lane'] = bool(is_in_path_corridor)
