"""
Diagnostic script to analyze highway_hanoi.mp4 perception performance,
camera orientation, horizon alignment, and model predictions.
"""

import cv2
import numpy as np
import os
import shutil
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui
from safety_adviser import HighwaySafetyAdviser

def analyze():
    video_path = 'highway_hanoi.mp4'
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Cannot open highway_hanoi.mp4")
        return

    detector = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-3.5)
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True)

    test_frame_indices = [30, 100, 300, 600, 1200]
    
    current_idx = 0
    saved_count = 0

    while cap.isOpened() and saved_count < len(test_frame_indices):
        ret, frame = cap.read()
        if not ret:
            break
        current_idx += 1

        result = detector.detect(frame)

        if current_idx in test_frame_indices:
            print(f"\n--- Diagnostic at Frame {current_idx} ---")
            lead = result['lead']
            lanes = result['lanes']
            calib = result['calibration']
            ego_speed = result['ego_speed_kmh']

            print(f"Ego speed (visual odometry): {ego_speed:.1f} km/h")
            print(f"Calibration: Pitch={calib['pitch_deg']:+.2f} deg, Yaw={calib['yaw_deg']:+.2f} deg")
            print(f"Lane Probabilities:")
            print(f"  Left near:  {lanes['left_near']['prob']:.3f}")
            print(f"  Right near: {lanes['right_near']['prob']:.3f}")
            print(f"  Left far:   {lanes['left_far']['prob']:.3f}")
            print(f"  Right far:  {lanes['right_far']['prob']:.3f}")
            print(f"Lead Vehicle:")
            print(f"  Valid:        {lead['valid']}")
            print(f"  Prob:         {lead.get('prob', 0.0):.3f}")
            print(f"  dRel:         {lead['dRel']:.1f} m")
            print(f"  yRel:         {lead['yRel']:.2f} m")
            print(f"  vRel:         {lead['vRel']:.2f} m/s")
            print(f"  is_same_lane: {lead['is_same_lane']}")

            # Save raw frame
            raw_path = f"hanoi_raw_f{current_idx}.jpg"
            cv2.imwrite(raw_path, frame)

            # Save model input view (512x256)
            model_view_path = f"hanoi_model_view_f{current_idx}.jpg"
            cv2.imwrite(model_view_path, result['model_view'])

            # Render full UI
            st = adviser.update(ego_speed, lead)
            ui_frame = draw_flowpilot_ui(frame.copy(), result, detector, fps=25.0, show_sidebar=True, safety_state=st)
            ui_path = f"hanoi_ui_f{current_idx}.jpg"
            cv2.imwrite(ui_path, ui_frame)

            saved_count += 1

    cap.release()
    print("\nSaved diagnostics successfully!")

if __name__ == "__main__":
    analyze()
