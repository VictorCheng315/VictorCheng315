"""Recover GPT-Image outputs that were generated but not copied (sandbox refused the symlinked target, 2026-11-30 13:00-13:28).

For each client session after the cutoff: read the batch request (ordered pid -> prompt), the ordered image tool calls
(prompt text) and the session's generated PNGs ordered by modification time. The k-th call is paired with the k-th file
only if the counts match; each call's prompt must equal the prompt of the pid it is assigned to (else skipped).
"""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = (ROOT / "data/p2/analysis/raw/gpt_image").resolve()
SESS = Path.home() / ".codex/sessions/2026/11/30"
GEN = Path.home() / ".codex/generated_images"
CUTOFF = "T12-56"

done, skipped = 0, []
for f in sorted(SESS.glob("rollout-2026-11-30T*.jsonl")):
    if f.name.split("rollout-2026-11-30")[1][:6] < CUTOFF:
        continue
    sid = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.jsonl$", f.name).group(1)
    req, calls = None, []
    for line in open(f):
        p = json.loads(line).get("payload", {})
        if req is None and p.get("type") == "message" and p.get("role") == "user":
            txt = "".join(c.get("text", "") for c in p.get("content", []))
            if "Save as" in txt:
                req = re.findall(r"Save as [^\n]*?/(e9_\d+)\.png\n\s+Prompt: (.+)", txt)
        if p.get("type") == "custom_tool_call" and "image_gen__imagegen" in p.get("input", ""):
            m = re.search(r'prompt:"((?:[^"\\]|\\.)*)"', p["input"])
            calls.append(json.loads('"' + m.group(1) + '"') if m else None)
    if not req or not (GEN / sid).exists():
        continue
    files = sorted((GEN / sid).glob("*.png"), key=lambda x: x.stat().st_mtime)
    if len(files) > len(calls) or len(files) < len(calls) - 1:  # last call may have been interrupted by the kill
        skipped.append((sid, "count mismatch", len(files), len(calls))); continue
    by_prompt = {}
    for pid, pr in req:
        by_prompt.setdefault(pr.strip(), []).append(pid)
    for c, img in zip(calls, files):
        pids = by_prompt.get((c or "").strip(), [])
        if not pids:
            skipped.append((sid, "prompt not matched")); continue
        pid = pids.pop(0)
        dst = RAW / f"{pid}.png"
        if not dst.exists():
            shutil.copy2(img, dst); done += 1
print("recovered", done, "skipped", skipped)
