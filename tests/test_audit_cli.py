import json
from pathlib import Path
from src.api.audit_cli import rotate_audit_log, summarize_audit_log

def _entry(zone_id: str, step_hour: int, mode: str, clamped: bool, ts: str) -> dict:
    return {"timestamp_utc": ts, "zone_id": zone_id, "step_hour": step_hour, "current_moisture_mm": 180.0, "raw_command": {"mode": mode, "irrigation_mm": 0.0, "diversion_mm": 12.0, "upcoming_rain_forecast_mm": 32.0}, "final_command": {"mode": mode, "irrigation_mm": 0.0, "diversion_mm": 10.0 if clamped else 12.0, "upcoming_rain_forecast_mm": 32.0}, "safety_clamped": clamped}

def test_empty_and_missing_log_handling(tmp_path: Path):
    m = tmp_path / "missing.jsonl"
    assert summarize_audit_log(m)["total_records"] == 0 and rotate_audit_log(m) is None
    e = tmp_path / "empty.jsonl"
    e.write_text("", encoding="utf-8")
    assert summarize_audit_log(e)["total_records"] == 0 and rotate_audit_log(e) is None

def test_summary_and_rotation(tmp_path: Path):
    p = tmp_path / "audit.jsonl"
    lines = [json.dumps(_entry("z1", 1, "PRE_STORM_DRAIN_AND_HOLD", True, "2026-12-12T01:00:00+00:00")), json.dumps(_entry("z2", 2, "STANDBY", False, "2026-12-12T02:00:00+00:00")), "{bad"]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    s = summarize_audit_log(p)
    assert s["total_records"] == 2 and s["malformed_lines"] == 1 and s["safety_clamped_count"] == 1
    assert summarize_audit_log(p, zone_id="z1")["total_records"] == 1
    arc = rotate_audit_log(p, keep_latest=1)
    assert arc is not None and len(p.read_text(encoding="utf-8").splitlines()) == 1
