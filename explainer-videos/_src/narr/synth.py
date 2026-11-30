"""script.json -> wavs + narr.json (adds wav path and duration to each chunk).
Usage: synth.py NAME [workdir]   (voice NARR_SID, default 50; speed NARR_SPEED, default 1.0)"""
import json, os, sys, hashlib
import soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttslib

name = sys.argv[1]
work = sys.argv[2] if len(sys.argv) > 2 else "/tmp/narr"
sid = int(os.environ.get("NARR_SID", "50")); speed = float(os.environ.get("NARR_SPEED", "1.0"))
items = json.load(open(f"{work}/{name}.script.json", encoding="utf-8"))["items"]
wdir = f"{work}/wav/{name}"; os.makedirs(wdir, exist_ok=True)
total = 0.0
for i, it in enumerate(items):
    for j, c in enumerate(it["chunks"]):
        key = hashlib.md5(f"{sid}|{speed}|{c['say']}".encode()).hexdigest()[:10]
        p = f"{wdir}/{i:03d}_{j}_{key}.wav"
        if not os.path.exists(p):
            x, sr = ttslib.synth(c["say"], sid, speed)
            sf.write(p, x, sr)
        info = sf.info(p)
        c["wav"] = p; c["dur"] = round(info.frames / info.samplerate, 3)
        total += c["dur"]
json.dump({"items": items}, open(f"{work}/{name}.narr.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(name, "speech seconds", round(total, 1))
