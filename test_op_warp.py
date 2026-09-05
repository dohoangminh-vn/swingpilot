import numpy as np

# Openpilot's exact implementation:
view_frame_from_device_frame = np.array([
  [ 0.,  1.,  0.],
  [ 0.,  0.,  1.],
  [ 1.,  0.,  0.]
])

def rot_from_euler(rpy):
    # ZYX convention: Rz(yaw) * Ry(pitch) * Rx(roll)
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    
    # Rz * Ry * Rx
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx

def get_view_frame_from_road_frame(roll, pitch, yaw, height):
    device_from_road = rot_from_euler([roll, pitch, yaw]).dot(np.diag([1, -1, -1]))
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

def get_camera_frame_from_medmodel_frame(camera_intrinsics, roll, pitch, yaw, height):
    camera_frame_from_road_frame = np.dot(camera_intrinsics,
        get_view_frame_from_road_frame(roll, pitch, yaw, height))
    camera_frame_from_ground = camera_frame_from_road_frame[:, (0, 1, 3)]
    medmodel_frame_from_ground = medmodel_frame_from_road_frame[:, (0, 1, 3)]
    ground_from_medmodel_frame = np.linalg.inv(medmodel_frame_from_ground)
    return np.dot(camera_frame_from_ground, ground_from_medmodel_frame)

w, h = 1920, 1080
f_cam = 910.0 * (w / 1280.0) # 1365.0
K_cam = np.array([
    [f_cam, 0.0, w / 2.0],
    [0.0, f_cam, h / 2.0],
    [0.0, 0.0, 1.0]
])

# Test with pitch = 0, pitch = 1.6 deg, pitch = 3.0 deg
for p_deg in [0.0, 1.6, 3.0, 5.0]:
    p_rad = np.radians(p_deg)
    warp = get_camera_frame_from_medmodel_frame(K_cam, 0.0, p_rad, 0.0, model_height)
    # Vanishing point in medmodel is (256, 47.6)
    vp_cam = warp @ np.array([256.0, 47.6, 1.0])
    vp_cam /= vp_cam[2]
    print(f"Pitch = {p_deg:4.1f} deg -> Vanishing Point in Camera Frame: u={vp_cam[0]:.1f}, v={vp_cam[1]:.1f} (Image center is {w/2}, {h/2})")
