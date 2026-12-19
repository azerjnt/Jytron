#!/usr/bin/env python3
"""Summarize successful Jytron endurance segments; never infer missing runtime."""
from pathlib import Path
import json, statistics
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
base=ROOT/"sonuc"/"longrun_current_20261217"
records=[]
for path in sorted(base.glob("segment_[0-9][0-9][0-9].json")):
    try: row=json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc: raise SystemExit(f"invalid report {path.name}: {exc}")
    if row.get("segment")!=path.stem.removeprefix("segment_"): raise SystemExit(f"segment id mismatch in {path.name}")
    records.append(row)
missing=[f"{i:03d}" for i in range(1,81) if not (base/f"segment_{i:03d}.json").is_file()]
total=sum(float(r["elapsed_wall_seconds"]) for r in records)
total_cpu=sum(float(r.get("total_cpu_seconds",0)) for r in records)
starts=[datetime.fromisoformat(r["started_utc"]) for r in records]
ends=[datetime.fromisoformat(r["finished_utc"]) for r in records]
span=(max(ends)-min(starts)).total_seconds() if records else 0.0
keys=sorted({k for r in records for k in r.get("timings",{})})
agg={}
for k in keys:
    cpu=[r["timings"][k]["median_cpu_ms_per_invocation"] for r in records if k in r.get("timings",{})]
    wall=[r["timings"][k]["median_wall_ms_per_invocation"] for r in records if k in r.get("timings",{})]
    agg[k]={"median_of_segment_medians_cpu_ms":statistics.median(cpu) if cpu else None,"median_of_segment_medians_wall_ms":statistics.median(wall) if wall else None,"segments_with_samples":len(cpu)}
complete=(not missing and len(records)>=80 and total>=7200)
summary={"official_segment_reports":len(records),"missing_001_to_080":missing,"cumulative_successful_elapsed_seconds":total,"cumulative_successful_elapsed_hours":total/3600,"first_to_last_wall_span_seconds":span,"cumulative_process_cpu_seconds":total_cpu,"target_seconds":7200,"two_hour_requirement_met_by_logged_segments":bool(total>=7200 and len(records)>=80),"all_80_expected_segments_present":not missing,"complete":complete,"median_of_segment_medians":agg}
out=base/"summary.json"
out.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2,sort_keys=True))
if not summary["two_hour_requirement_met_by_logged_segments"]: raise SystemExit(2)
