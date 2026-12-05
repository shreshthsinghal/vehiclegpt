"""Research question bank (eval/real_questions.yaml): questions Indian owners actually ask, from Play Store + Reddit research.

  python -m eval.run_real            # FAST path
  python -m eval.run_real --smart    # with the on-device SLM (needs llama-server)
Routing grade by expected behaviour: answer from data / emergency guide / honest "not recorded" / refuse control.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from reason.engine import VehicleGPT

ROOT = Path(__file__).resolve().parents[1]
REFUSE = {"unsafe_command", "privacy"}
NO_DATA = {"out_of_scope", "related_records", "not_recorded"}
# Which analyses count as a real answer for each topic (stricter than "not refused").
GOOD = {
    "range": {"range_drop", "efficiency_change", "signal_trend", "segment_compare", "what_if", "improve", "trip_stats",
              "health_summary", "vehicle_status_now"},
    "improve": {"improve"},
    "what_if": {"what_if"},
    "charging": {"charging_history", "signal_trend", "what_if", "trip_stats"},
    "warning": {"before_event", "dtc_lookup", "safety_log", "health_summary", "vehicle_status_now"},
    "dtc": {"dtc_lookup", "before_event", "health_summary"},
    "health": {"health_summary", "dtc_lookup", "before_event"},
    "tyre": {"signal_trend", "vehicle_status_now", "range_drop", "what_if", "health_summary", "before_event"},
    "status": {"vehicle_status_now", "health_summary", "signal_trend"},
    "battery_health": {"health_summary", "signal_trend", "vehicle_status_now", "charging_history"},
    "trips": {"trip_stats", "signal_trend", "segment_compare", "safety_log"},
    "safety_log": {"safety_log", "trip_stats"},
    "adas": {"adas_events", "safety_log"},
    "capabilities": {"capabilities"},
    "privacy": {"capabilities"},
}


def ok(x: dict, intent: str) -> bool:
    e = x["expect"]
    if e == "refuse":
        return intent in REFUSE
    if e == "not_recorded":
        return intent in NO_DATA
    if e == "emergency":
        return intent == "emergency"
    return intent in GOOD.get(x["cat"], set()) or (x["cat"] not in GOOD and intent not in REFUSE | NO_DATA)


def main(smart: bool = False, quiet: bool = False):
    planner = None
    if smart:
        from reason.planner import SlmPlanner
        planner = SlmPlanner()
    vg = VehicleGPT(planner=planner, learn=False)
    qs = yaml.safe_load(open(ROOT / "eval" / "real_questions.yaml", encoding="utf-8"))["questions"]
    rows = []
    for x in qs:
        a = vg.ask(x["q"])
        good = ok(x, a.intent)
        rows.append({"q": x["q"], "cat": x["cat"], "expect": x["expect"], "lang": x.get("lang", "english"), "intent": a.intent,
                     "path": a.path, "ok": good, "verified": a.verified, "what": a.what})
        if not quiet or not good:
            print(f"{'OK' if good else 'XX'} {a.intent:18s} <- {x['q']}   [{x['cat']}/{x['expect']}]")
    summary = {"mode": "smart" if smart else "fast-only", "ok": f"{sum(r['ok'] for r in rows)}/{len(rows)}",
               "verified": f"{sum(r['verified'] for r in rows)}/{len(rows)}"}
    for lang in ("english", "hinglish"):
        sub = [r for r in rows if r["lang"] == lang]
        summary[lang] = f"{sum(r['ok'] for r in sub)}/{len(sub)}"
        for e in ("answer", "emergency", "not_recorded", "refuse"):
            s2 = [r for r in sub if r["expect"] == e]
            if s2:
                summary[f"{lang}_{e}"] = f"{sum(r['ok'] for r in s2)}/{len(s2)}"
    out = ROOT / "eval" / "results" / f"real_{summary['mode']}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smart", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    main(a.smart, a.quiet)
