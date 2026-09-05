import cv2
import numpy as np
from lead_detector import FlowpilotLeadDetector

cap = cv2.VideoCapture('highway_hanoi.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 5550)
det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

for f in range(5550, 5560):
    ret, frame = cap.read()
    curr_tensor, model_view = det.preprocess(frame)
    if det.prev_frame_tensor is None:
        det.prev_frame_tensor = curr_tensor
    input_imgs = np.concatenate([det.prev_frame_tensor, curr_tensor], axis=0)[np.newaxis, ...]
    det.prev_frame_tensor = curr_tensor
    
    outputs = det.session.run(None, {
        'input_imgs': input_imgs,
        'desire': det.desire,
        'traffic_convention': det.traffic_convention,
        'initial_state': det.state
    })[0]
    det.state = outputs[:, det.OUTPUT_SIZE:det.TOTAL_OUTPUT_SIZE]
    
    if f == 5559:
        raw_output = outputs[0]
        lead_data = raw_output[det.LEAD_IDX:det.LEAD_PROB_IDX]
        lead_prob_raw = raw_output[det.LEAD_PROB_IDX:det.LEAD_PROB_IDX + 3]
        
        print("=== LEAD PROBABILITIES ===")
        for t_idx, p in enumerate(lead_prob_raw):
            print(f"t={t_idx*2}s: raw={p:.3f}, sigmoid={1.0/(1.0+np.exp(-p)):.3f}")
            
        print("\n=== ALL 5 LEAD MHP HYPOTHESES ===")
        for i in range(det.LEAD_MHP_N):
            data = lead_data[i * det.LEAD_MHP_GROUP_SIZE : (i + 1) * det.LEAD_MHP_GROUP_SIZE]
            score = data[-det.LEAD_MHP_SELECTION]
            d_rel = data[0]
            y_rel = data[1]
            v_rel = data[2]
            a_rel = data[3]
            d_std = np.exp(data[24])
            print(f"Hypothesis {i}: score={score:8.2f} | dRel={d_rel:6.2f}m | yRel={y_rel:6.2f}m | vRel={v_rel:6.2f}m/s | dStd={d_std:6.2f}")

cap.release()
