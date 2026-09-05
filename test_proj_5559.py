import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)
# Set screen dimensions 1920x1080
det._update_warp_matrices(1920, 1080)

# At 14.5m:
# Point on left lane line:
pt_line = det.project_point(14.5, 0.27, det.cam_height)
# Point on lead vehicle:
pt_lead = det.project_point(14.5, 0.62, det.cam_height)
# Point on 0.0:
pt_center = det.project_point(14.5, 0.0, det.cam_height)
# Point on truck (e.g. at 25m, y=2.0m):
pt_truck = det.project_point(25.0, 1.5, det.cam_height)

print(f"pt_center: {pt_center}")
print(f"pt_line (y=0.27): {pt_line}")
print(f"pt_lead (y=0.62): {pt_lead}")
print(f"pt_truck: {pt_truck}")
