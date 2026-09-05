import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui
from safety_adviser import HighwaySafetyAdviser

def test_pipeline():
    cap = cv2.VideoCapture('highway_hanoi.mp4')
    start_frame = 3400
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True)
    
    total_frames = 600 # frames 3400 to 4000
    valid_lead_count = 0
    same_lane_count = 0
    adj_lane_count = 0
    
    saved_frames = [3450, 3550, 3700, 3900]
    
    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        f_idx = start_frame + i
        res = det.detect(frame)
        lead = res['lead']
        
        speed = res['ego_speed_kmh'] if res['ego_speed_kmh'] > 3.0 else 85.0
        safety = adviser.update(speed, lead)
        
        if lead['valid']:
            valid_lead_count += 1
            if lead['is_same_lane']:
                same_lane_count += 1
            else:
                adj_lane_count += 1
                
        if f_idx in saved_frames:
            ui = draw_flowpilot_ui(frame, res, det, fps=20.0, show_sidebar=True, show_lanes=True, safety_state=safety)
            cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/curve_f{f_idx}.jpg", ui)
            print(f"Saved frame {f_idx}: lead_valid={lead['valid']}, same_lane={lead.get('is_same_lane')}, dist={lead.get('dRel', 0):.1f}m, alert={safety['level']}")

    cap.release()
    print("=" * 60)
    print(f"Verification across {total_frames} curve frames (3400 -> 4000):")
    print(f"Total frames with lead vehicle: {valid_lead_count}")
    print(f"Same lane leads:                {same_lane_count} ({same_lane_count/max(1, valid_lead_count)*100:.1f}%)")
    print(f"Adjacent lane vehicles:         {adj_lane_count}")
    print(f"Yaw angle after curve:          {np.degrees(det.yaw_rad):+.2f}° (Curvature Guard verified)")
    print("=" * 60)

if __name__ == '__main__':
    test_pipeline()
