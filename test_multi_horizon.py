import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui

def get_view_frame_from_road_frame(roll, pitch, yaw, height):
    view_frame_from_device_frame = np.array([
        [ 0.,  1.,  0.],
        [ 0.,  0.,  1.],
        [ 1.,  0.,  0.]
    ])
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    device_from_road = (Rz @ Ry @ Rx).dot(np.diag([1, -1, -1]))
    view_from_road = view_frame_from_device_frame.dot(device_from_road)
    return np.hstack((view_from_road, [[0], [height], [0]]))

MEDMODEL_INPUT_SIZE = (512, 256)
MEDMODEL_CY = 47.6
medmodel_fl = 910.0
model_height = 1.22
medmodel_intrinsics = np.array([
  [medmodel_fl,  0.0,  0.5 * MEDMODEL_INPUT_SIZE[0]],
  [0.0,  medmodel_fl,                   MEDMODEL_CY],
  [0.0,  0.0,                                   1.0]
])
medmodel_frame_from_road_frame = np.dot(medmodel_intrinsics,
  get_view_frame_from_road_frame(0, 0, 0, model_height))

def get_camera_frame_from_medmodel(camera_intrinsics, roll, pitch, yaw, height):
    camera_frame_from_road_frame = np.dot(camera_intrinsics,
        get_view_frame_from_road_frame(roll, pitch, yaw, height))
    camera_frame_from_ground = camera_frame_from_road_frame[:, (0, 1, 3)]
    medmodel_frame_from_ground = medmodel_frame_from_road_frame[:, (0, 1, 3)]
    ground_from_medmodel_frame = np.linalg.inv(medmodel_frame_from_ground)
    return np.dot(camera_frame_from_ground, ground_from_medmodel_frame)

cap = cv2.VideoCapture('vd_highway.mp4')
detector = FlowpilotLeadDetector()

# Set pitch = -1.8 deg (horizon at y=583)
p_rad = np.radians(-1.8)
detector.pitch_rad = p_rad
detector.calib_alpha = 0.0 # freeze calibration so it doesn't drift

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
f_cam = 910.0 * (w / 1280.0)
K_cam = np.array([
    [f_cam, 0.0, w / 2.0],
    [0.0, f_cam, h / 2.0],
    [0.0, 0.0, 1.0]
])

detector.warp_matrix = get_camera_frame_from_medmodel(K_cam, 0.0, p_rad, 0.0, model_height)
detector.warp_inv = np.linalg.inv(detector.warp_matrix)
detector.last_frame_w = w
detector.last_frame_h = h

for i in range(160):
    ret, frame = cap.read()
    if not ret:
        break
    # detect
    curr_tensor, model_view = detector.preprocess(frame)
    if detector.prev_frame_tensor is None:
        detector.prev_frame_tensor = curr_tensor
    input_imgs = np.concatenate([detector.prev_frame_tensor, curr_tensor], axis=0)[np.newaxis, ...]
    detector.prev_frame_tensor = curr_tensor
    
    outputs = detector.session.run(None, {
        'input_imgs': input_imgs,
        'desire': detector.desire,
        'traffic_convention': detector.traffic_convention,
        'initial_state': detector.state
    })[0]
    detector.state = outputs[:, detector.OUTPUT_SIZE:detector.TOTAL_OUTPUT_SIZE]
    
    lanes = detector._parse_lanes(outputs[0])
    plan = detector._parse_plan(outputs[0])
    lead = detector._parse_lead(outputs[0])
    
    detector._reproject_lanes(lanes)
    detector._reproject_plan(plan, ribbon_width=1.7)
    
    if lead['valid'] and lead['vRel'] < -0.3:
        lead['ttc'] = float(lead['dRel'] / max(abs(lead['vRel']), 1e-3))
    else:
        lead['ttc'] = float('inf')
    lead['triangle'] = detector.get_lead_triangle(lead['dRel'], lead['yRel']) if lead['valid'] else {'valid': False}
    
    res = {
        'lead': lead,
        'lanes': lanes,
        'plan': plan,
        'ego_speed_kmh': 85.0,
        'calibration': {'calibrated': True, 'pitch_deg': -1.8, 'yaw_deg': 0.0}
    }
    
    if i in [50, 100, 150]:
        disp = draw_flowpilot_ui(frame.copy(), res, detector, 30.0, show_sidebar=True, show_lanes=True)
        cv2.imwrite(f'perfect_horizon_frame_{i}.jpg', disp)
        print(f"Saved perfect_horizon_frame_{i}.jpg: LeftProb={lanes['left_near']['prob']*100:.1f}%, RightProb={lanes['right_near']['prob']*100:.1f}%")

cap.release()
