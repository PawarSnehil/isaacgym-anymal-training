"""Build the static replay from the saved rigid-body samples."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = root / "isaac_trial/ppo_recovery"
frames = []
for line in (data / "live-419.jsonl").read_text().splitlines():
    f = json.loads(line)
    assert f["step"] == len(frames) + 1 and len(f["legs"]) == 16
    contact = dict(zip(f["labels"], f["loaded"]))
    frames.append(dict(
        joints=[[round(x-b,5) for x,b in zip(joint,f["body"])] for joint in f["legs"]],
        feet=[contact[k+"_FOOT"] for k in ("LF","RF","LH","RH")],
        **{k:round(f[k],6) for k in ("tilt","power","slip","gain","distance")},
    ))
assert len(frames)==1000
(root/"docs/frames.js").write_text("const frames="+json.dumps(frames,allow_nan=False,separators=(",",":"))+";\n",encoding="utf8")
