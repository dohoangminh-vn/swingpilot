"""
Highway Safety Advisory System adhering to Vietnamese Traffic Law:
Nghị định 168/2024/NĐ-CP & Luật Trật tự, An toàn giao thông đường bộ.

Anti-Panic Design Philosophy:
- Tier 1 (Advisory): Warm Amber glow border (BGR: 30, 165, 255), HUD safe distance card,
  clear Vietnamese voice announcement + 2 gentle 'ting' chimes 500ms apart.
  Hysteresis (+3m) and debounce (3 frames) prevent alert flapping.
- Tier 2 (Critical): Red emergency alert (BGR: 15, 15, 222) if TTC < 2.2s or distance < 12m.
- Background audio thread using Windows native MCI (zero dependency, zero vision FPS drop).
"""

import os
import time
import queue
import threading
import ctypes
import numpy as np

# Alert Levels
ALERT_NONE = 0
ALERT_ADVISORY = 1      # Decree 168 safe distance advisory (Amber #FFA500)
ALERT_CRITICAL = 2      # Imminent collision / emergency braking (Red)

# Color Constants (OpenCV BGR)
COLOR_ADVISORY_BGR = (30, 165, 255)   # Amber (RGB: 255, 165, 30)
COLOR_CRITICAL_BGR = (15, 15, 222)   # Alert Red (RGB: 222, 15, 15)
COLOR_SAFE_BGR = (40, 143, 43)       # Engaged Green (RGB: 43, 143, 40)


class SoundPlayer:
    """
    Asynchronous native Windows Multimedia (MCI) sound engine.
    Queues and plays voice advisories and dual-ting chimes in a background daemon thread
    so the vision perception pipeline runs at maximum FPS without hitching.
    """
    def __init__(self, sounds_dir=None):
        if sounds_dir is None:
            sounds_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds")
        self.sounds_dir = sounds_dir
        self.queue = queue.Queue(maxsize=10)
        self.is_muted = False
        self._is_playing = False
        self._alias_counter = 0

        # Start daemon background audio worker
        self.worker = threading.Thread(target=self._audio_loop, daemon=True)
        self.worker.start()

    def _mci_cmd(self, command):
        """Sends command string to Windows native winmm MCI API."""
        buf = ctypes.create_unicode_buffer(256)
        return ctypes.windll.winmm.mciSendStringW(command, buf, 255, 0)

    def _play_file(self, filepath, alias, is_mp3=False):
        """Opens, plays, and closes an audio file synchronously within the worker thread."""
        if not os.path.exists(filepath):
            return False
        
        type_str = " type mpegvideo" if is_mp3 else " type waveaudio"
        # Close alias first in case it was opened previously
        self._mci_cmd(f'close {alias}')
        
        open_cmd = f'open "{os.path.abspath(filepath)}"{type_str} alias {alias}'
        if self._mci_cmd(open_cmd) != 0:
            # Fallback without type specification
            if self._mci_cmd(f'open "{os.path.abspath(filepath)}" alias {alias}') != 0:
                return False
                
        self._mci_cmd(f'play {alias} wait')
        self._mci_cmd(f'close {alias}')
        return True

    def _audio_loop(self):
        """Worker thread processing audio requests sequentially."""
        ting_path = os.path.join(self.sounds_dir, "ting.wav")
        while True:
            try:
                task = self.queue.get()
                if task is None:
                    break
                
                action, param = task
                if self.is_muted:
                    self.queue.task_done()
                    continue

                self._is_playing = True
                self._alias_counter = (self._alias_counter + 1) % 1000

                if action == "advisory":
                    safe_dist = param
                    voice_file = os.path.join(self.sounds_dir, f"voice_{int(safe_dist)}m.mp3")
                    v_alias = f"voc_{self._alias_counter}"
                    t_alias = f"ting_{self._alias_counter}"

                    # 1. Play Vietnamese voice announcement: "Cảnh báo giới hạn khoảng cách XX mét"
                    if os.path.exists(voice_file):
                        self._play_file(voice_file, v_alias, is_mp3=True)
                    
                    # 2. First gentle chime
                    if os.path.exists(ting_path):
                        self._play_file(ting_path, t_alias, is_mp3=False)
                        
                        # 3. 500ms pause between chimes (as specified in Decree 168 prompt)
                        time.sleep(0.5)
                        
                        # 4. Second gentle chime
                        self._play_file(ting_path, t_alias, is_mp3=False)

                elif action == "critical":
                    t_alias = f"crit_{self._alias_counter}"
                    if os.path.exists(ting_path):
                        self._play_file(ting_path, t_alias, is_mp3=False)
                        time.sleep(0.25)
                        self._play_file(ting_path, t_alias, is_mp3=False)

                self._is_playing = False
                self.queue.task_done()
            except Exception as e:
                self._is_playing = False
                # Silently catch and proceed
                pass

    def play_advisory(self, safe_dist):
        """Requests playback of advisory voice + dual tingting."""
        if self.is_muted or self._is_playing:
            return False
        try:
            self.queue.put_nowait(("advisory", safe_dist))
            return True
        except queue.Full:
            return False

    def play_critical(self):
        """Requests playback of critical emergency chimes."""
        if self.is_muted:
            return False
        try:
            self.queue.put_nowait(("critical", None))
            return True
        except queue.Full:
            return False

    def toggle_mute(self):
        """Toggles audio mute state."""
        self.is_muted = not self.is_muted
        return self.is_muted

    def set_mute(self, muted: bool):
        self.is_muted = bool(muted)


class HighwaySafetyAdviser:
    """
    Implements highway following distance compliance logic according to:
    - Nghị định 168/2024/NĐ-CP
    - Luật Trật tự, an toàn giao thông đường bộ

    Speed & Safe Distance Brackets:
      v < 60 km/h:         d_safe = 35 m
      60 <= v < 80 km/h:   d_safe = 55 m   (e.g., 70 km/h -> < 55m triggers warning)
      80 <= v < 100 km/h:  d_safe = 70 m
      v >= 100 km/h:       d_safe = 100 m

    Anti-Panic Architecture:
      - Debounce: requires 3 consecutive violating frames before triggering advisory.
      - Hysteresis: +3.0m required to clear advisory status (prevents flicker).
      - Audio cooldown: 10s between audio alerts for the same bracket.
      - Lead filtering: applies only when lead vehicle is in the same lane (`is_same_lane=True`).
    """

    DEBOUNCE_FRAMES = 3
    HYSTERESIS_M = 3.0
    AUDIO_COOLDOWN_SEC = 10.0
    CRITICAL_TTC_SEC = 2.2
    CRITICAL_DIST_M = 12.0
    MIN_HIGHWAY_SPEED_KMH = 15.0  # Speed below which highway distance advisory is suppressed (TH1: parked/red light)

    def __init__(self, sounds_dir=None):
        self.sound_player = SoundPlayer(sounds_dir=sounds_dir)
        self.current_level = ALERT_NONE
        
        # Debounce and hysteresis tracking
        self.violation_frame_count = 0
        self.safe_frame_count = 0
        self.last_audio_time = 0.0
        self.last_alerted_dist = 0
        self.active_safe_dist = 0

    @staticmethod
    def get_regulation_distance(ego_speed_kmh):
        """
        Returns (safe_distance_m, bracket_label) per Decree 168/2024.
        """
        if ego_speed_kmh >= 100.0:
            return 100.0, "v >= 100 km/h"
        elif ego_speed_kmh >= 80.0:
            return 70.0, "80 <= v < 100 km/h"
        elif ego_speed_kmh >= 60.0:
            return 55.0, "60 <= v < 80 km/h"
        else:
            return 35.0, "v < 60 km/h"

    def update(self, ego_speed_kmh, lead_info):
        """
        Evaluates current perception state against Decree 168 regulations.

        Args:
            ego_speed_kmh (float): Current vehicle speed in km/h.
            lead_info (dict): Lead vehicle data from FlowpilotLeadDetector.

        Returns:
            dict: Comprehensive safety state for HUD rendering.
        """
        now = time.time()
        
        # Determine whether a valid lead vehicle is present in the current driving lane
        lead_valid = lead_info.get('valid', False)
        same_lane = lead_info.get('is_same_lane', False)
        is_tracked_lead = lead_valid and same_lane

        d_safe, bracket_label = self.get_regulation_distance(ego_speed_kmh)
        is_stationary = (ego_speed_kmh < self.MIN_HIGHWAY_SPEED_KMH)

        if not is_tracked_lead:
            # No lead vehicle in our lane -> clear advisory and reset counters
            self.violation_frame_count = 0
            self.safe_frame_count += 1
            if self.safe_frame_count > 2:
                self.current_level = ALERT_NONE
                self.active_safe_dist = 0

            return {
                'level': ALERT_NONE,
                'has_lead': False,
                'd_rel': None,
                'd_safe': d_safe,
                'diff_m': None,
                'ego_speed_kmh': ego_speed_kmh,
                'bracket_label': bracket_label,
                'is_same_lane': False,
                'is_stationary': is_stationary,
                'is_muted': self.sound_player.is_muted,
                'warning_title': None,
                'warning_detail': None,
                'border_color_bgr': None
            }

        # Lead is valid and in the same lane
        self.safe_frame_count = 0
        d_rel = float(lead_info['dRel'])
        ttc = float(lead_info.get('ttc', float('inf')))

        # Check Tier 2: Critical Emergency Collision (Active even at low speeds if rolling into car ahead)
        is_critical = (d_rel < 2.5 and ego_speed_kmh > 5.0) or (d_rel < self.CRITICAL_DIST_M and ego_speed_kmh >= self.MIN_HIGHWAY_SPEED_KMH) or (ttc < self.CRITICAL_TTC_SEC and ego_speed_kmh >= self.MIN_HIGHWAY_SPEED_KMH)

        if is_critical:
            self.current_level = ALERT_CRITICAL
            self.violation_frame_count = self.DEBOUNCE_FRAMES
            self.active_safe_dist = d_safe
            
            # Critical emergency audio (if cooldown permits)
            if (now - self.last_audio_time) > 4.0:
                self.sound_player.play_critical()
                self.last_audio_time = now

            return {
                'level': ALERT_CRITICAL,
                'has_lead': True,
                'd_rel': d_rel,
                'd_safe': d_safe,
                'diff_m': d_rel - d_safe,
                'ego_speed_kmh': ego_speed_kmh,
                'bracket_label': bracket_label,
                'is_same_lane': True,
                'is_stationary': is_stationary,
                'is_muted': self.sound_player.is_muted,
                'warning_title': "PHANH KHẨN CẤP / BRAKE!",
                'warning_detail': f"Cự ly: {d_rel:.1f} m  |  TTC: {ttc:.1f}s",
                'border_color_bgr': COLOR_CRITICAL_BGR
            }

        # TH1: Stationary / Urban Traffic Stop Handling (v < 15 km/h)
        # Suppress highway distance advisory when parked or stopped at red lights
        if is_stationary:
            self.current_level = ALERT_NONE
            self.violation_frame_count = 0
            self.active_safe_dist = 0
            
            # Gentle parking proximity notice if creeping very close (< 2.0m)
            if d_rel < 2.0 and ego_speed_kmh > 1.0:
                title = "CHÚ Ý: CỰ LY ĐỖ XE GẦN (< 2.0m)"
                detail = f"Cự ly xe trước: {d_rel:.1f} m  |  Đang dừng / đỗ xe"
                border_col = COLOR_ADVISORY_BGR
            else:
                title = None
                detail = None
                border_col = None

            return {
                'level': ALERT_NONE,
                'has_lead': True,
                'd_rel': d_rel,
                'd_safe': d_safe,
                'diff_m': d_rel - d_safe,
                'ego_speed_kmh': ego_speed_kmh,
                'bracket_label': "ĐỨNG YÊN / ĐÔ THỊ",
                'is_same_lane': True,
                'is_stationary': True,
                'is_muted': self.sound_player.is_muted,
                'warning_title': title,
                'warning_detail': detail,
                'border_color_bgr': border_col
            }

        # TH2: Highway Speed (v >= 15 km/h) -> Check Tier 1: Decree 168 Distance Advisory
        threshold_to_enter = d_safe
        threshold_to_exit = (self.active_safe_dist if self.active_safe_dist > 0 else d_safe) + self.HYSTERESIS_M

        if self.current_level == ALERT_ADVISORY:
            # We are currently in advisory; use hysteresis threshold to exit
            if d_rel >= threshold_to_exit:
                self.current_level = ALERT_NONE
                self.violation_frame_count = 0
                self.active_safe_dist = 0
            else:
                # Still in advisory state
                # Check if bracket changed to a stricter one (e.g. car sped up from 75 to 85 km/h -> 55m to 70m)
                bracket_escalated = (d_safe > self.active_safe_dist)
                cooldown_expired = (now - self.last_audio_time) > self.AUDIO_COOLDOWN_SEC

                if bracket_escalated or (cooldown_expired and d_rel < (d_safe - 2.0)):
                    self.sound_player.play_advisory(d_safe)
                    self.last_audio_time = now
                    self.active_safe_dist = d_safe
        else:
            # Currently NOT in advisory; check if distance violates regulation
            if d_rel < threshold_to_enter:
                self.violation_frame_count += 1
                if self.violation_frame_count >= self.DEBOUNCE_FRAMES:
                    self.current_level = ALERT_ADVISORY
                    self.active_safe_dist = d_safe
                    
                    # Play voice + dual ting chimes
                    if (now - self.last_audio_time) > 4.0:
                        self.sound_player.play_advisory(d_safe)
                        self.last_audio_time = now
            else:
                self.violation_frame_count = 0
                self.current_level = ALERT_NONE

        # Format output text for HUD display
        if self.current_level == ALERT_ADVISORY:
            title = f"GIỮ KHOẢNG CÁCH AN TOÀN (NĐ 168/2024)"
            detail = f"Hiện tại: {d_rel:.1f} m  |  Quy định: > {int(d_safe)} m ({int(round(ego_speed_kmh))} km/h)"
            border_color = COLOR_ADVISORY_BGR
        else:
            title = None
            detail = None
            border_color = None

        return {
            'level': self.current_level,
            'has_lead': True,
            'd_rel': d_rel,
            'd_safe': d_safe,
            'diff_m': d_rel - d_safe,
            'ego_speed_kmh': ego_speed_kmh,
            'bracket_label': bracket_label,
            'is_same_lane': True,
            'is_stationary': False,
            'is_muted': self.sound_player.is_muted,
            'warning_title': title,
            'warning_detail': detail,
            'border_color_bgr': border_color
        }

    def toggle_mute(self):
        """Toggles audio mute on/off."""
        return self.sound_player.toggle_mute()
