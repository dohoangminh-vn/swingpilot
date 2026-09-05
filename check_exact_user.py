import cv2
from lead_detector import FlowpilotLeadDetector
from demo import draw_flowpilot_ui

cap = cv2.VideoCapture('highway_hanoi.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 5560)
det = FlowpilotLeadDetector(use_gpu=False, initial_pitch_deg=-6.5)

for f in range(5560, 5700):
    ret, frame = cap.read()
    if not ret:
        break
    res = det.detect(frame)
    lead = res['lead']
    if lead['valid'] and 14.0 <= lead['dRel'] <= 14.8 and lead['yRel'] < 0:
        print(f"Candidate F{f}: dRel={lead['dRel']:.1f}m, yRel={lead['yRel']:.2f}m, prob={lead['prob']:.2f}")
    if f in [5590, 5620, 5650, 5680]:
        ui = draw_flowpilot_ui(frame, res, det, fps=25.0, show_sidebar=True, show_lanes=True)
        cv2.imwrite(f"C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/f{f}_ui.jpg", ui)

cap.release()
print("Done check 5560-5700.")
