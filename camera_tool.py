"""
Camera Discovery, Diagnostics & Alignment Tool for Phone-as-Dashcam.
Scans for USB/DirectShow cameras (Iriun, DroidCam, external webcams),
tests network streams (RTSP/HTTP), measures live FPS and latency,
and provides a Windshield Mounting & Horizon Alignment Guide.

Usage:
    python camera_tool.py                  # Auto-scan and open first available camera
    python camera_tool.py --index 1        # Open specific camera index (e.g. Phone via Iriun/DroidCam)
    python camera_tool.py --url "http://192.168.43.1:8080/video"   # Test phone IP stream
"""

import sys
import time
import argparse
import cv2
import numpy as np

def scan_available_cameras(max_tested=4):
    """Probes camera indices 0 through max_tested using standard Windows backends."""
    available = []
    print("\nScanning for connected camera devices...")
    for idx in range(max_tested):
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                available.append({
                    'index': idx,
                    'width': w,
                    'height': h
                })
                print(f"  [Found] Camera Index {idx}: Resolution {w}x{h}")
            cap.release()
    if not available:
        print("  [Warning] No camera devices detected.")
    print()
    return available

def draw_alignment_grid(frame, pitch_deg=0.0):
    """
    Renders windshield mounting alignment grid:
    - Vertical center line (align with center of car hood / windshield)
    - Horizontal horizon reference line (adjust pitch so this matches real horizon)
    - Vanishing point crosshair
    """
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2

    # Visual overlay layer
    overlay = frame.copy()

    # 1. Horizon Line (Adjusted subtly by pitch)
    pitch_offset = int(pitch_deg * 15) # ~15 pixels per degree
    horizon_y = int(np.clip(cy + pitch_offset, 50, h - 50))

    # Horizon line (Cyan with glow)
    cv2.line(overlay, (0, horizon_y), (w, horizon_y), (255, 220, 0), 2, cv2.LINE_AA)
    # Dashed tick marks along horizon
    for x in range(0, w, 40):
        cv2.line(overlay, (x, horizon_y - 5), (x, horizon_y + 5), (255, 220, 0), 1, cv2.LINE_AA)

    # 2. Vertical Center Axis (Car centerline / hood vanishing line)
    cv2.line(overlay, (cx, 0), (cx, h), (0, 255, 200), 1, cv2.LINE_AA)
    cv2.circle(overlay, (cx, horizon_y), 8, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.circle(overlay, (cx, horizon_y), 2, (0, 0, 255), -1, cv2.LINE_AA)

    # 3. Windshield Guideline Cone (Typical ~50-60 deg view angle)
    pt_left = (int(cx - w * 0.45), h)
    pt_right = (int(cx + w * 0.45), h)
    cv2.line(overlay, (cx, horizon_y), pt_left, (100, 180, 255), 1, cv2.LINE_AA)
    cv2.line(overlay, (cx, horizon_y), pt_right, (100, 180, 255), 1, cv2.LINE_AA)

    # Blend overlay with 40% transparency for unobtrusive reference
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    # Text guides
    cv2.putText(frame, f"HORIZON REFERENCE (Pitch: {pitch_deg:+.1f} deg)", (cx + 15, horizon_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, "CENTER AXIS", (cx + 8, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 200), 1, cv2.LINE_AA)

def main():
    parser = argparse.ArgumentParser(description="Phone Dashcam Connection & Alignment Diagnostics")
    parser.add_argument("--index", type=int, default=None, help="Camera Index (e.g. 0, 1, 2)")
    parser.add_argument("--url", type=str, default=None, help="Network stream URL (e.g. http://192.168.43.1:8080/video)")
    parser.add_argument("--width", type=int, default=1280, help="Requested capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Requested capture height (default: 720)")
    args = parser.parse_args()

    # Step 1: Scan devices if no specific source provided
    if args.url is None and args.index is None:
        cams = scan_available_cameras(max_tested=4)
        if cams:
            target_idx = cams[-1]['index'] # Pick highest index (external camera / phone over built-in)
            print(f"Selecting Camera Index {target_idx} (use --index X to specify another)")
        else:
            target_idx = 0
            print("Defaulting to Camera Index 0")
        source = target_idx
        is_index = True
    elif args.url:
        source = args.url
        is_index = False
    else:
        source = args.index
        is_index = True

    print("=" * 65)
    print(" Flowpilot Phone Dashcam Tool: Live Setup & Alignment")
    print("=" * 65)
    print(f" Source:       {source}")
    print(f" Target Mode:  {args.width}x{args.height} @ 30fps")
    print(" Hotkeys:")
    print("   'g'       : Toggle Windshield Alignment Grid & Horizon Guide")
    print("   '[' / '-' : Adjust Guide Pitch Down (-0.5 deg)")
    print("   ']' / '+' : Adjust Guide Pitch Up (+0.5 deg)")
    print("   's'       : Capture and save calibration frame")
    print("   'q' / ESC : Exit")
    print("=" * 65)

    if is_index:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    else:
        cap = cv2.VideoCapture(source)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    if not cap.isOpened():
        print(f"\n[Error] Could not connect to camera source: {source}")
        print("Troubleshooting tips:")
        print("  1. If using DroidCam / Iriun: ensure the PC client is open and connected to phone.")
        print("  2. Try running 'python camera_tool.py --index 0' or 'python camera_tool.py --index 1'.")
        print("  3. If using IP stream: ensure PC is connected to same Wi-Fi / Hotspot.")
        return

    show_grid = True
    pitch_guide = -3.5 # Standard openpilot default
    fps = 0.0
    frame_count = 0
    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[Warning] Failed to receive frame from camera stream.")
            time.sleep(0.05)
            continue

        frame_count += 1
        elapsed = time.time() - t_start
        if elapsed > 0.4:
            fps = frame_count / elapsed
            frame_count = 0
            t_start = time.time()

        h, w = frame.shape[:2]

        # Draw alignment overlay if enabled
        if show_grid:
            draw_alignment_grid(frame, pitch_deg=pitch_guide)

        # Draw HUD diagnostics panel at top-left
        hud_w, hud_h = 320, 85
        sub = frame[15:15+hud_h, 15:15+hud_w]
        rect = np.full_like(sub, (20, 22, 25), dtype=np.uint8)
        cv2.addWeighted(rect, 0.75, sub, 0.25, 0, sub)
        cv2.rectangle(frame, (15, 15), (15 + hud_w, 15 + hud_h), (50, 60, 70), 1)

        cv2.putText(frame, f"CAM: {source} ({w}x{h} @ {fps:.1f} FPS)", (25, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(frame, f"PITCH GUIDE: {pitch_guide:+.1f} deg", (25, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"GRID: {'ON (Press g)' if show_grid else 'OFF'}", (25, 84),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 190, 200), 1, cv2.LINE_AA)

        cv2.imshow("Flowpilot Camera Diagnostics & Mount Alignment", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('g'):
            show_grid = not show_grid
        elif key in [ord('['), ord('-')]:
            pitch_guide -= 0.5
        elif key in [ord(']'), ord('+')]:
            pitch_guide += 0.5
        elif key == ord('s'):
            filename = f"phone_mount_calib_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            print(f"[Saved] Captured calibration snapshot: {filename}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
