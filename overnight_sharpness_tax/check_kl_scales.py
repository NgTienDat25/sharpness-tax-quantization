import json
from pathlib import Path

ROOT = Path(r"D:\ACL2027_AI_HANDOFF\research\compression_monoculture")

for p in sorted(ROOT.rglob("*audit*.json")) + sorted(ROOT.rglob("*kl*.json")) + sorted(ROOT.rglob("*step0*.json")):
    if p.stat().st_size < 200_000:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "kl" in txt.lower() or "rel_frob" in txt.lower() or "ppl" in txt.lower():
            print("FILE:", p.relative_to(ROOT))
            try:
                d = json.loads(txt)
                print(" ", str(d)[:350])
            except Exception:
                pass
