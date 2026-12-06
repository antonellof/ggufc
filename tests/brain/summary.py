"""Summarize one robot run (tests/brain/robot.sh output directory) as JSON: per spoken
command, what the ears heard, what the brain chose and said and how long the decision took,
and the brain and ears images' start-up lines; the body's own summary.
  python3 tests/brain/summary.py RUN_DIR OUT.json"""
import json
import re
import sys

run, out = sys.argv[1], sys.argv[2]
strip = lambda s: re.sub(r"\x1b\[[0-9;]*m", "", s)
brain = [strip(l.rstrip("\n")) for l in open(f"{run}/brain.txt", encoding="utf-8", errors="replace")]
ears = [strip(l.rstrip("\n")) for l in open(f"{run}/ears.txt", encoding="utf-8", errors="replace")]
legs = [strip(l.rstrip("\n")) for l in open(f"{run}/legs.txt", encoding="utf-8", errors="replace")]
turns, cur = [], None
for l in brain:
    if l.startswith("heard "):
        cur = {"heard": l[len("heard "):].strip().strip('"')}
        turns.append(cur)
    elif l.startswith("sees ") and cur is not None:
        cur["scene"] = l[len("sees "):].strip()
    elif l.startswith("does ") and cur is not None:
        m = re.match(r"does\s+(.*?), says \"(.*)\" \((\d+) ms\)", l)
        if m:
            cur.update({"intent": m[1], "says": m[2], "decision_ms": int(m[3])})
ears_turns = [json.loads(l) for l in ears if l.startswith("{\"turn\"")]
for t, e in zip(turns, ears_turns):
    t["ears"] = {k: e[k] for k in e if k not in ("heard_ids", "ids")}
ms = sorted(t["decision_ms"] for t in turns if "decision_ms" in t)
summary = {
    "run": run,
    "start": {"brain": brain[0], "ears": ears[0], "legs": legs[0]},
    "commands": len(turns),
    "decision_ms": {"min": ms[0], "max": ms[-1], "median": ms[len(ms) // 2]} if ms else None,
    "turns": turns,
    "body": json.load(open(f"{run}/body.json")),
}
json.dump(summary, open(out, "w"), indent=1, ensure_ascii=False)
print(f"{len(turns)} commands, decision {summary['decision_ms']}")
