"""
Visual verification script for Decree 168/2024 Safety Advisory HUD in demo.py.
Extracts frames from vd_highway.mp4, runs detection at 70 km/h,
triggers advisory state, and saves rendered HUD frames for visual inspection.
"""

import cv2
import os
from lead_detector import FlowpilotLeadDetector
from safety_adviser import HighwaySafetyAdviser, ALERT_ADVISORY
from demo import draw_flowpilot_ui

def test_render():
    video_path = "vd_highway.mp4"
    if not os.path.exists(video_path):
        print(f"Video {video_path} not found.")
        return

    cap = cv2.VideoCapture(video_path)
    detector = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-3.5)
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True) # Mute during headless visual capture

    frame_idx = 0
    saved = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        result = detector.detect(frame)
        
        # Test Decree 168 at 70 km/h (Regulation distance = 55m)
        lead = result['lead']
        safety_state = adviser.update(70.0, lead)

        # Save frame when advisory is triggered and lead vehicle is present
        if safety_state['level'] == ALERT_ADVISORY and lead['valid'] and frame_idx > 40:
            rendered = draw_flowpilot_ui(frame, result, detector, fps=24.0, show_sidebar=True, safety_state=safety_state)
            out_path = "decree168_advisory_hud.jpg"
            cv2.imwrite(out_path, rendered)
            print(f"[Success] Captured Advisory HUD at frame {frame_idx}:")
            print(f"  Speed: 70 km/h | Safe Req: > {safety_state['d_safe']}m | Actual: {lead['dRel']:.1f}m")
            print(f"  Saved to: {out_path}")
            saved = True
            break

    cap.release()
    if not saved:
        print("[Warning] Did not reach advisory state during short test clip.")

if __name__ == "__main__":
    test_render()
