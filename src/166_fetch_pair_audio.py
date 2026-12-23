"""Fetch a 30 s mid-track clip for every original/cover version of the pair manifest (research use, not redistributed).
Usage (server): python src/166_fetch_pair_audio.py pairs_sample.csv OUTDIR [workers=12]
Output: OUTDIR/audio/<version_id>.flac (44.1 kHz stereo, 30 s) and OUTDIR/fetch_status.csv
Needs yt-dlp in the venv and an ffmpeg binary (FFMPEG env var, default ~/era_market/bin/ffmpeg)."""
import csv, os, re, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
man, out = sys.argv[1], sys.argv[2]
W = int(sys.argv[3]) if len(sys.argv) > 3 else 12
FF = os.environ.get("FFMPEG", os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/bin/ffmpeg"))
YT = os.environ.get("YTDLP", os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/venv/bin/yt-dlp"))
os.makedirs(f"{out}/audio", exist_ok=True); lock = threading.Lock(); resume_at = [0.0]
BOT_PAUSE = int(os.environ.get('BOT_PAUSE', 1800))  # seconds to wait when YouTube asks to confirm we are not a bot
def duration(p):
    r = subprocess.run([FF, "-i", p], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0
def fetch(job):
    vid, urls = job; dst = f"{out}/audio/{vid}.flac"
    if os.path.exists(dst): return vid, "exists", ""
    why = "no_url"
    for u in urls:
        with tempfile.TemporaryDirectory(dir=out) as td:
            for attempt in range(8):
                while time.time() < resume_at[0]: time.sleep(10)
                try:
                    r = subprocess.run([YT, "-q", "--no-warnings", "-f", "bestaudio", "--max-filesize", "100M", "--sleep-requests", "1",
                                        "-o", f"{td}/a.%(ext)s", u], capture_output=True, text=True, timeout=240)
                except subprocess.TimeoutExpired:
                    r = None; break
                if r.returncode and "not a bot" in r.stderr:
                    with lock: resume_at[0] = max(resume_at[0], time.time() + BOT_PAUSE)
                    continue
                break
            if r is None: why = "timeout"; continue
            if r.returncode and "not a bot" in r.stderr: why = "bot_blocked"; continue
            fs = [f for f in os.listdir(td) if f.startswith("a.")]
            if r.returncode or not fs:
                why = "unavailable" if "unavailable" in r.stderr.lower() or "private" in r.stderr.lower() else "dl_error"; continue
            src = f"{td}/{fs[0]}"; d = duration(src)
            if d < 35: why = "too_short"; continue
            ss = max(0, d / 2 - 15)
            c = subprocess.run([FF, "-y", "-loglevel", "error", "-ss", f"{ss:.2f}", "-i", src, "-t", "30", "-ac", "2",
                                "-ar", "44100", dst], capture_output=True)
            if c.returncode == 0 and os.path.exists(dst): return vid, "ok", u
            why = "ffmpeg_error"
    return vid, why, ""
jobs = {}
import random
rows_ = list(csv.DictReader(open(man))); random.Random(0).shuffle(rows_)  # shuffle pairs so every era cell is covered early under rate limits
for r in rows_:
    jobs[r["orig_version_id"]] = r["orig_youtube"].split()
    jobs[r["cover_version_id"]] = r["cover_youtube"].split()
with open(f"{out}/fetch_status.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["version_id", "status", "url"]); n = 0
    with ThreadPoolExecutor(W) as ex:
        for vid, st, u in ex.map(fetch, jobs.items()):
            w.writerow([vid, st, u]); n += 1
            if n % 100 == 0: f.flush(); print(n, "of", len(jobs), flush=True)
print("done", len(jobs))
