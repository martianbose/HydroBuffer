import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

DEFAULT_LOG_PATH = Path("logs/decision_audit.jsonl")

def _load_records(log_path: Path) -> tuple[list[dict[str, Any]], int]:
    if not log_path.exists():
        return [], 0
    records, malformed = [], 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            records.append(json.loads(raw))
        except json.JSONDecodeError:
            malformed += 1
    return records, malformed

def summarize_audit_log(log_path: Path = DEFAULT_LOG_PATH, zone_id: str | None = None) -> dict[str, Any]:
    records, malformed = _load_records(log_path)
    if zone_id:
        records = [r for r in records if r.get("zone_id") == zone_id]
    modes, zones, clamped = Counter(), Counter(), 0
    for rec in records:
        zones[str(rec.get("zone_id", "unknown"))] += 1
        modes[str((rec.get("final_command") or {}).get("mode", "UNKNOWN"))] += 1
        if rec.get("safety_clamped"):
            clamped += 1
    return {"file": str(log_path), "exists": log_path.exists(), "total_records": len(records), "malformed_lines": malformed, "safety_clamped_count": clamped, "first_timestamp_utc": records[0].get("timestamp_utc") if records else None, "last_timestamp_utc": records[-1].get("timestamp_utc") if records else None, "by_zone": dict(zones), "by_mode": dict(modes)}

def rotate_audit_log(log_path: Path = DEFAULT_LOG_PATH, keep_latest: int = 0) -> Path | None:
    if not log_path.exists() or log_path.stat().st_size == 0:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_path = log_path.with_name(f"{log_path.stem}.{stamp}.jsonl")
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    archive_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log_path.write_text("\n".join(lines[-keep_latest:]) + "\n" if keep_latest > 0 else "", encoding="utf-8")
    return archive_path

def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize or rotate HydroBuffer JSONL audit logs.")
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("summary")
    sp.add_argument("--zone-id", type=str, default=None)
    rp = sub.add_parser("rotate")
    rp.add_argument("--keep-latest", type=int, default=0)
    args = parser.parse_args()
    if args.command == "summary":
        print(json.dumps(summarize_audit_log(args.log_path, args.zone_id), indent=2))
    elif args.command == "rotate":
        arc = rotate_audit_log(args.log_path, args.keep_latest)
        print(f"No non-empty log file to rotate at {args.log_path}" if arc is None else f"Rotated audit log to {arc}")

if __name__ == "__main__":
    main()
