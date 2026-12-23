"""Build a cross-era original-cover pair manifest from Discogs-VI-YT metadata (no audio involved).
Usage: python team_discussion/build_pair_manifest.py data_local/discogs_vi/main/Discogs-VI-YT-20240701.jsonl OUT.csv [per_cell=40] [seed=0]
(the stored manifests used per_cell=60, pairs_sample.csv, and per_cell=150, results/pairs_150.csv; seed 0)
Rules: only years 1960-2026 count (the project's era range; invalid years such as 0 are dropped); version year = earliest 'released' of its tracks within 1960-2026;
original = earliest version of the clique with such a year (releases before 1960 are ignored, so this can be a later cover, or a pre-1960 recording labelled with a reissue year);
cover = a version with a different artist-id set (not equal; sets may overlap) and year gap >= 10; one pair per clique (the earliest or the latest such cover, 50/50);
pairs are binned by (original decade, cover decade) and at most per_cell pairs are drawn per bin."""
import csv, json, random, sys, collections
fn, out = sys.argv[1], sys.argv[2]
per_cell = int(sys.argv[3]) if len(sys.argv) > 3 else 40
rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
cells = collections.defaultdict(list)
def info(v):
    ys = [int(t["released"][:4]) for t in v["tracks"] if t.get("released", "")[:4].isdigit() and 1960 <= int(t["released"][:4]) <= 2026]
    if not ys or not v.get("youtube_video"): return None
    t0 = min(v["tracks"], key=lambda t: int(t["released"][:4]) if t.get("released", "")[:4].isdigit() and 1960 <= int(t["released"][:4]) <= 2026 else 9999)
    art = frozenset(a for t in v["tracks"] for a in (t["track_artist_ids"] or t["release_artist_ids"]))
    names = t0["track_artist_names"] or t0["release_artist_names"]
    return dict(year=min(ys), art=art, artist="; ".join(names), title=t0["track_title"],
                version_id=v["version_id"], yt=" ".join(y["url"] for y in v["youtube_video"][:2]))
for line in open(fn, encoding="utf-8"):
    c = json.loads(line)
    vs = sorted(filter(None, (info(v) for v in c["versions"])), key=lambda x: x["year"])
    if len(vs) < 2: continue
    o = vs[0]
    cov = [x for x in vs[1:] if x["art"] != o["art"] and x["year"] - o["year"] >= 10]
    if not cov: continue
    x = cov[-1] if len(cov) > 1 and rng.random() < 0.5 else cov[0]
    cells[(o["year"] // 10 * 10, x["year"] // 10 * 10)].append((c["clique_id"], o, x))
rows = []
for k in sorted(cells):
    L = cells[k]; rng.shuffle(L); rows += L[:per_cell]
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["clique_id", "orig_decade", "cover_decade", "year_gap", "orig_version_id", "orig_year", "orig_artist",
                "orig_title", "orig_youtube", "cover_version_id", "cover_year", "cover_artist", "cover_title", "cover_youtube"])
    for cid, o, x in rows:
        w.writerow([cid, o["year"] // 10 * 10, x["year"] // 10 * 10, x["year"] - o["year"], o["version_id"], o["year"],
                    o["artist"], o["title"], o["yt"], x["version_id"], x["year"], x["artist"], x["title"], x["yt"]])
print("cells", len(cells), "pairs", len(rows), "per_cell", per_cell)
