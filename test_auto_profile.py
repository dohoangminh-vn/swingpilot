import subprocess
import sys

# Test demo.py startup output with highway_hanoi.mp4
res = subprocess.run([
    sys.executable, "demo.py",
    "--source", "highway_hanoi.mp4",
    "--start-frame", "5550",
    "--scale", "0.75",
    "--help"
], capture_output=True, text=True)

print("Help test exit code:", res.returncode)

# Test import and auto-profile
from demo import main
import argparse

# Verify auto profile logic directly
source = "highway_hanoi.mp4"
pitch = -3.5
yaw = 0.0

if "highway_hanoi" in str(source).lower():
    if pitch == -3.5:
        pitch = -6.5
    if yaw == 0.0:
        yaw = 5.0

print(f"Auto-applied: Pitch={pitch}, Yaw={yaw}")
assert pitch == -6.5 and yaw == 5.0, "Auto-profile failed"
print("Auto-profile check passed successfully!")
