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
    # ZYX convention: Rz(yaw) * Ry(pitch) * Rx(roll)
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
for _ in range(50):
    ret, frame = cap.read()
cap.release()

h, w = frame.shape[:2]
f_cam = 910.0 * (w / 1280.0) # 1365.0
K_cam = np.array([
    [f_cam, 0.0, w / 2.0],
    [0.0, f_cam, h / 2.0],
    [0.0, 0.0, 1.0]
])

for pitch_deg in [1.6, 0.0, -1.8, -2.2]:
    p_rad = np.radians(pitch_deg)
    warp_mat = get_camera_frame_from_medmodel(K_cam, 0.0, p_rad, 0.0, model_height)
    warp_inv = np.linalg.inv(warp_mat)
    
    detector = FlowpilotLeadDetector()
    detector.warp_matrix = warp_mat
    detector.warp_inv = warp_inv
    detector.pitch_rad = p_rad
    detector.last_frame_w = w
    detector.last_frame_h = h
    
    # Run preprocess & detect without auto-calibration overriding pitch
    transformed_bgr = cv2.warpPerspective(frame, warp_inv, (512, 256), flags=cv2.INTER_LINEAR)
    tensor = detector._bgr_to_yuv420_tensor(transformed_bgr)
    
    # run inference
    input_imgs = np.concatenate([tensor, tensor], axis=0)[np.newaxis, ...]
    outputs = detector.session.run(None, {
        'input_imgs': input_imgs,
        'desire': detector.desire,
        'traffic_convention': detector.traffic_convention,
        'initial_state': detector.state
    })[0]
    
    lanes = detector._parse_lanes(outputs[0])
    plan = detector._parse_plan(outputs[0])
    lead = detector._parse_lead(outputs[0])
    lead['ttc'] = float('inf')
    lead['triangle'] = {'valid': False}
    
    detector._reproject_lanes(lanes)
    detector._reproject_plan(plan, ribbon_width=1.7)
    
    res = {
        'lead': lead,
        'lanes': lanes,
        'plan': plan,
        'ego_speed_kmh': 85.0,
        'calibration': {'calibrated': True, 'pitch_deg': pitch_deg, 'yaw_deg': 0.0}
    }
    
    disp = draw_flowpilot_ui(frame.copy(), res, detector, 30.0, show_sidebar=False, show_lanes=True)
    cv2.imwrite(f'compare_pitch_{pitch_deg:+.1f}.jpg', disp)
    lp = lanes['left_near']['prob'] * 100
    rp = lanes['right_near']['prob'] * 100
    print(f'Saved compare_pitch_{pitch_deg:+.1f}.jpg: LeftProb={lp:.1f}%, RightProb={rp:.1f}%')
