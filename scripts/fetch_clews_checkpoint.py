#!/usr/bin/env python3
"""Download the Discogs-VI CLEWS checkpoint (dvi-clews/) without fetching the whole 8.7 GB Zenodo archive.
Zenodo record 10.5281/zenodo.15045900, file clews.zip; only these two members are read with HTTP range requests and written to
<root>/ext/clews/dvi-clews/. The checkpoint is verified against the sha256 of the file used for the report.
usage (repository root): python scripts/fetch_clews_checkpoint.py"""
import hashlib, io, os, sys, urllib.request, zipfile
URL = "https://zenodo.org/api/records/15045900/files/clews.zip/content"
PREFIX = "dvi-clews/"; CKPT = "dvi-clews/checkpoint_best.ckpt"
SHA = "227eb14cb04272d14477c436912b9dde3ccab66d4ba7cdffb1f68e31a26d34ea"
root = os.environ.get("ERA_MARKET_ROOT", os.getcwd()); dst = os.path.join(root, "ext", "clews")

class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        for attempt in range(5):   # the first request (redirect to the storage host) can take more than 30 s
            try: r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=300); break
            except Exception:
                if attempt == 4: raise
        self.size = int(r.headers["Content-Range"].split("/")[1]); self.final = r.geturl()
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off; return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.final, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
                data = urllib.request.urlopen(req, timeout=300).read(); break
            except Exception as e:
                if attempt == 4: raise
        b[:len(data)] = data; self.pos += len(data); return len(data)

zf = zipfile.ZipFile(io.BufferedReader(RangeFile(URL), buffer_size=1 << 26))   # 64 MiB per range request
names = [n for n in (CKPT, PREFIX + "configuration.yaml") if n in zf.namelist()]   # the two files used for the report (checkpoint_last.ckpt is not needed)
assert CKPT in names, [n for n in zf.namelist() if n.startswith(PREFIX)]
os.makedirs(dst, exist_ok=True)
for n in names:
    out = os.path.join(dst, n)
    if os.path.exists(out) and os.path.getsize(out) == zf.getinfo(n).file_size: print("exists", n); continue
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with zf.open(n) as s, open(out + ".part", "wb") as d:
        while chunk := s.read(1 << 24): d.write(chunk)
    os.replace(out + ".part", out); print("fetched", n, os.path.getsize(out))
h = hashlib.sha256(); f = open(os.path.join(dst, CKPT), "rb")
while chunk := f.read(1 << 24): h.update(chunk)
print("sha256", h.hexdigest()); sys.exit(0 if h.hexdigest() == SHA else "checkpoint sha256 differs from the file used for the report")
