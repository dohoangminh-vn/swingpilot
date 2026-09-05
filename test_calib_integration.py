import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui, HighwaySafetyAdviser

def test_integration(video_path, start_frame, num_frames, output_jpg):
    print(f"\n=======================================================")
    print(f"Testing Flowpilot Integrated Auto-Calibrator: {video_path}")
    print(f"=======================================================")
    
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    detector = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=0.0, initial_yaw_deg=0.0)
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True)
    
    last_annotated = None
    
    for f in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
            
        result = detector.detect(frame)
        safety_state = adviser.update(result['ego_speed_kmh'] if result['ego_speed_kmh'] > 3.0 else 70.0, result['lead'])
        
        calib = result['calibration']
        lead = result['lead']
        
        if f % 40 == 0 or f == num_frames - 1:
            lead_info = f"d={lead['dRel']:.1f}m, y={lead['yRel']:+.2f}m, same_lane={lead.get('is_same_lane')}" if lead['valid'] else "None"
            print(f"Frame {f:4d} | Calib: {calib['status']:16s} | Pitch: {calib['pitch_deg']:+5.2f}°, Yaw: {calib['yaw_deg']:+5.2f}° | Lead: {lead_info}")
            
        last_annotated = draw_flowpilot_ui(frame, result, detector, 30.0, show_sidebar=True, show_lanes=True, safety_state=safety_state)

    cap.release()
    if last_annotated is not None:
        cv2.imwrite(output_jpg, last_annotated)
        print(f"Saved test screenshot to: {output_jpg}")

if __name__ == '__main__':
    test_integration('ct1.mp4', start_frame=100, num_frames=200, output_jpg='test_autocalib_ct1.jpg')
    test_integration('highway_hanoi.mp4', start_frame=5360, num_frames=200, output_jpg='test_autocalib_hanoi.jpg')
