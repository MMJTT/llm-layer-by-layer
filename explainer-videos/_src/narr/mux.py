"""timeline.json + silent render -> narrated mp4 + zh/en/bilingual srt.
Usage: mux.py NAME raw.mp4 timeline.json outdir"""
import json, os, subprocess, sys
import numpy as np, soundfile as sf

name, raw, tl, outdir = sys.argv[1:5]
d = json.load(open(tl, encoding="utf-8"))
SR = 24000
dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", raw]).decode())
track = np.zeros(int((dur + 1) * SR), dtype=np.float32)
for c in d["chunks"]:
    x, sr = sf.read(c["wav"], dtype="float32")
    assert sr == SR
    s = int(round(c["t"] * SR))
    e = min(len(track), s + len(x))
    track[s:e] += x[: e - s]
for c in d.get("clips", []):
    x, sr = sf.read(c["wav"], dtype="float32")
    assert sr == SR
    s = int(round(c["t"] * SR))
    e = min(len(track), s + len(x))
    track[s:e] += x[: e - s]
track = track[: int(dur * SR)]
peak = np.abs(track).max() or 1.0
track = track * (0.89 / peak)
wav = f"/tmp/narr/{name}_voice.wav"
sf.write(wav, track, SR)


def ts(x):
    h = int(x // 3600); m = int(x % 3600 // 60); s = x % 60
    return f"{h:02d}:{m:02d}:{int(s):02d},{min(999, int(round((s - int(s)) * 1000))):03d}"


ch = d["chunks"]
cues = []
for i, c in enumerate(ch):
    start = c["t"] - 0.1
    end = c["t"] + c["d"] + 0.12
    if i + 1 < len(ch):
        end = min(end + 0.6, ch[i + 1]["t"] - 0.12)
    cues.append((max(0, start), max(start + 0.5, end), c["zh"], c["en"]))
for tag, f in (("zh", lambda z, e: z), ("en", lambda z, e: e), ("zh-en", lambda z, e: z + "\n" + e)):
    with open(f"{outdir}/{name}.{tag}.srt", "w", encoding="utf-8") as fh:
        for k, (s, e, z, en) in enumerate(cues, 1):
            fh.write(f"{k}\n{ts(s)} --> {ts(e)}\n{f(z, en)}\n\n")
out = f"{outdir}/{name}.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "slow", "-crf", "26", "-tune", "animation", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "80k", "-ac", "1", "-ar", "24000", "-movflags", "+faststart",
                "-metadata", "comment=", "-shortest", out], check=True)
print(out, os.path.getsize(out) // 1024, "KB")
