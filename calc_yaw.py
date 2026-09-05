import cv2
import numpy as np

frame = cv2.imread("C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/f5559_raw.jpg")
h, w = frame.shape[:2]

# Let's trace lines:
# 1. Median barrier edge:
# At bottom: (100, 900), at middle: (600, 700), towards horizon
# 2. Left broken line:
# At bottom: (880, 1080), at 15m: (970, 780), at horizon: (1060, 620)
# 3. Right broken line:
# At bottom: (1600, 1080), at 30m: (1300, 780), at horizon: (1150, 620)
# 4. Right barrier:
# At bottom: (1920, 950), at horizon: (1250, 620)

# Let's see where the lane center at the horizon is:
# Between left broken line (1060, 620) and right broken line (1150, 620):
# Center is (1060 + 1150) / 2 = 1105 !
vp_x = 1105
vp_y = 620

print(f"Road center at horizon: x={vp_x}, y={vp_y}")
print(f"Screen center: x={w//2} (960), y={h//2} (540)")
print(f"Offset from screen center: dx={vp_x - 960} pixels to the right!")

# How many degrees of camera YAW is 145 pixels?
# f_cam = 910 * (1920 / 1280) = 1365 pixels
# yaw_deg = np.degrees(np.arctan2(145, 1365))
yaw_offset_deg = np.degrees(np.arctan2(vp_x - 960, 1365))
print(f"Camera YAW offset: {yaw_offset_deg:+.2f} degrees!")
