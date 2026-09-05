"""
Automated unit & integration test for HighwaySafetyAdviser
Validating Decree 168/2024 compliance, hysteresis, debounce, and sound queuing.
"""

from safety_adviser import (
    HighwaySafetyAdviser,
    ALERT_NONE,
    ALERT_ADVISORY,
    ALERT_CRITICAL,
    COLOR_ADVISORY_BGR,
    COLOR_CRITICAL_BGR
)

def test_speed_brackets():
    adviser = HighwaySafetyAdviser()
    
    # 1. Below 60 km/h -> 35m
    d, label = adviser.get_regulation_distance(50.0)
    assert d == 35.0, f"Expected 35m for 50 km/h, got {d}"
    
    # 2. 60 - 80 km/h -> 55m (user's specific example: 70 km/h)
    d, label = adviser.get_regulation_distance(70.0)
    assert d == 55.0, f"Expected 55m for 70 km/h, got {d}"
    
    # 3. 80 - 100 km/h -> 70m
    d, label = adviser.get_regulation_distance(90.0)
    assert d == 70.0, f"Expected 70m for 90 km/h, got {d}"
    
    # 4. >= 100 km/h -> 100m
    d, label = adviser.get_regulation_distance(110.0)
    assert d == 100.0, f"Expected 100m for 110 km/h, got {d}"
    print("[PASS] Speed brackets match Decree 168/2024 perfectly.")

def test_debounce_and_hysteresis():
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True) # Mute audio output during unit test
    
    # Driving at 70 km/h, lead car at 48m (< 55m safe distance)
    lead_violating = {'valid': True, 'is_same_lane': True, 'dRel': 48.0, 'ttc': 15.0}
    
    # Frame 1: Debouncing (count = 1) -> No alert yet
    s1 = adviser.update(70.0, lead_violating)
    assert s1['level'] == ALERT_NONE, f"Expected NONE on frame 1, got {s1['level']}"
    
    # Frame 2: Debouncing (count = 2) -> No alert yet
    s2 = adviser.update(70.0, lead_violating)
    assert s2['level'] == ALERT_NONE, f"Expected NONE on frame 2, got {s2['level']}"
    
    # Frame 3: Debounce reached (count = 3) -> Triggers ALERT_ADVISORY
    s3 = adviser.update(70.0, lead_violating)
    assert s3['level'] == ALERT_ADVISORY, f"Expected ADVISORY on frame 3, got {s3['level']}"
    assert s3['border_color_bgr'] == COLOR_ADVISORY_BGR
    assert "GIỮ KHOẢNG CÁCH" in s3['warning_title']
    print("[PASS] Debounce (3 frames) verified.")
    
    # Test Hysteresis:
    # Lead distance increases to 56m (which is > 55m, but < 55m + 3m hysteresis = 58m)
    lead_hysteresis = {'valid': True, 'is_same_lane': True, 'dRel': 56.0, 'ttc': 20.0}
    s4 = adviser.update(70.0, lead_hysteresis)
    assert s4['level'] == ALERT_ADVISORY, "Hysteresis failed: Should remain ADVISORY at 56m (exit is 58m)"
    
    # Lead distance increases to 58.5m (>= 58m) -> Advisory should clear
    lead_safe = {'valid': True, 'is_same_lane': True, 'dRel': 58.5, 'ttc': 30.0}
    s5 = adviser.update(70.0, lead_safe)
    assert s5['level'] == ALERT_NONE, "Expected ALERT_NONE after distance clears hysteresis"
    print("[PASS] Hysteresis (+3m) verified.")

def test_lane_filtering():
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True)
    
    # Vehicle in adjacent lane (is_same_lane = False) at 40m, car at 70 km/h
    lead_other_lane = {'valid': True, 'is_same_lane': False, 'dRel': 40.0, 'ttc': 10.0}
    for _ in range(5):
        s = adviser.update(70.0, lead_other_lane)
        assert s['level'] == ALERT_NONE, "Vehicle in adjacent lane should not trigger advisory"
    print("[PASS] Lane filtering (same-lane only) verified.")

def test_critical_collision():
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True)
    
    # Imminent crash: distance = 10m (< 12m) or TTC = 1.5s (< 2.2s)
    lead_critical = {'valid': True, 'is_same_lane': True, 'dRel': 10.5, 'ttc': 1.4}
    s = adviser.update(70.0, lead_critical)
    assert s['level'] == ALERT_CRITICAL
    assert s['border_color_bgr'] == COLOR_CRITICAL_BGR
    assert "PHANH KHẨN CẤP" in s['warning_title']
    print("[PASS] Critical emergency collision tier verified.")

def test_stationary_suppression():
    """TH1: Car stopped at red light / parked behind a car at 3.5m (speed = 0 or < 15 km/h)."""
    adviser = HighwaySafetyAdviser()
    adviser.sound_player.set_mute(True)
    
    lead_close = {'valid': True, 'is_same_lane': True, 'dRel': 3.5, 'ttc': 99.0}
    # Stopped at 0 km/h: distance is 3.5m, highway distance alert MUST be suppressed
    s_stop = adviser.update(0.0, lead_close)
    assert s_stop['level'] == ALERT_NONE, f"Expected NONE at 0 km/h, got {s_stop['level']}"
    assert s_stop['is_stationary'] is True, "Expected is_stationary to be True"
    assert s_stop['border_color_bgr'] is None, "Expected border to be clear"
    
    # Crawling at 8 km/h in a traffic queue:
    s_crawl = adviser.update(8.0, lead_close)
    assert s_crawl['level'] == ALERT_NONE
    assert s_crawl['is_stationary'] is True
    print("[PASS] Stationary suppression (TH1: parked / red light) verified.")

if __name__ == "__main__":
    test_speed_brackets()
    test_debounce_and_hysteresis()
    test_lane_filtering()
    test_critical_collision()
    test_stationary_suppression()
    print("\nALL SAFETY ADVISER TESTS PASSED SUCCESSFULLY!")

