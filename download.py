#!/usr/bin/env python3
"""Download finished ladder matches from the public W3Champions API.

Each page of up to 100 matches is saved as its own gzipped JSON file:
    data/raw/gm{mode}/s{season}/off{offset:08d}.json.gz
so the download can be stopped and resumed at any time (existing pages are skipped).

Usage:
    python3 download.py survey                 # count matches per mode and season -> data/manifest.json
    python3 download.py fetch [--modes 1,4] [--seasons 25,24] [--workers 2] [--limit-pages N]

Stdlib only. Be polite: default 2 parallel requests, at most 8, retries with backoff.
This is a community-run server. Download only what you need, and consider asking the W3Champions team first.
"""
import argparse
import gzip
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://website-backend.w3champions.com/api"
UA = "wc3-match-dataset/0.1 (research; +https://github.com/fekoester/wc3-matches)"
MAX_WORKERS = 8  # community server: please do not go higher
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
MANIFEST = os.path.join(DATA, "manifest.json")
PAGE = 100

# Standard ladder modes (see W3C.Contracts GameMode enum). Fun modes can be added with --modes.
MODES = {1: "1v1", 2: "2v2", 3: "3v3", 4: "4v4", 5: "FFA", 6: "2v2_AT", 8: "4v4_AT", 11: "1v1_tournament"}

_print_lock = threading.Lock()


def log(*a):
    with _print_lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(path, params, tries=8):
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    delay = 5.0
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                raise
            wait = float(e.headers.get("Retry-After") or delay)
            log(f"HTTP {e.code} on {url}; retry in {wait:.0f}s")
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            wait = delay
            log(f"{type(e).__name__} {e} on {url}; retry in {wait:.0f}s")
        time.sleep(wait + random.random())
        delay = min(delay * 2, 600)
    raise RuntimeError(f"gave up on {url}")


def seasons():
    return sorted(s["id"] for s in get("ladder/seasons", {}))


def survey(args):
    manifest = {}
    if os.path.exists(MANIFEST):
        manifest = json.load(open(MANIFEST))
    modes = parse_list(args.modes) or list(MODES)
    for gm in modes:
        for s in parse_list(args.seasons) or seasons():
            key = f"{gm}/{s}"
            if key in manifest and not args.refresh:
                continue
            d = get("matches", {"offset": 0, "pageSize": 1, "gameMode": gm, "season": s})
            manifest[key] = {"gameMode": gm, "season": s, "count": d["count"],
                             "surveyed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            log(f"mode {gm} ({MODES.get(gm, '?')}) season {s}: {d['count']} matches")
            os.makedirs(DATA, exist_ok=True)
            json.dump(manifest, open(MANIFEST + ".tmp", "w"), indent=1)
            os.replace(MANIFEST + ".tmp", MANIFEST)
            time.sleep(0.3)
    total = sum(v["count"] for v in manifest.values())
    log(f"total {total} matches in {sum(1 for v in manifest.values() if v['count'])} mode/season slices")


def page_path(gm, s, off):
    return os.path.join(RAW, f"gm{gm}", f"s{s}", f"off{off:08d}.json.gz")


def fetch_page(gm, s, off):
    path = page_path(gm, s, off)
    if os.path.exists(path):
        return 0
    d = get("matches", {"offset": off, "pageSize": PAGE, "gameMode": gm, "season": s})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump({"gameMode": gm, "season": s, "offset": off, "count": d["count"],
                   "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "matches": d["matches"]}, f)
    os.replace(tmp, path)
    return len(d["matches"])


def fetch(args):
    if not os.path.exists(MANIFEST):
        sys.exit("run `download.py survey` first")
    manifest = json.load(open(MANIFEST))
    modes = parse_list(args.modes) or list(MODES)
    want_s = parse_list(args.seasons)
    jobs = []
    for gm in modes:  # modes in the given order; seasons newest first
        slices = sorted((v for v in manifest.values() if v["gameMode"] == gm and v["count"]
                         and (not want_s or v["season"] in want_s)), key=lambda v: -v["season"])
        for v in slices:
            # +1 page of slack for the live season, where new matches push old ones down
            n = (v["count"] + PAGE - 1) // PAGE + (1 if v["season"] == max(x["season"] for x in manifest.values()) else 0)
            jobs += [(gm, v["season"], i * PAGE) for i in range(n)]
    todo = [j for j in jobs if not os.path.exists(page_path(*j))]
    if args.limit_pages:
        todo = todo[: args.limit_pages]
    args.workers = max(1, min(args.workers, MAX_WORKERS))
    log(f"{len(jobs)} pages in total, {len(jobs) - len(todo)} already on disk, fetching {len(todo)} "
        f"with {args.workers} workers")
    t0, done, got = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch_page, *j): j for j in todo}
        for f in as_completed(futs):
            got += f.result()
            done += 1
            if done % 50 == 0 or done == len(todo):
                rate = done / (time.time() - t0)
                eta = (len(todo) - done) / rate / 3600 if rate else 0
                log(f"{done}/{len(todo)} pages, {got} matches, {rate:.2f} pages/s, ETA {eta:.1f} h "
                    f"(last: mode {futs[f][0]} season {futs[f][1]})")


def parse_list(s):
    return [int(x) for x in s.split(",")] if s else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("survey")
    a.add_argument("--modes"); a.add_argument("--seasons"); a.add_argument("--refresh", action="store_true")
    b = sub.add_parser("fetch")
    b.add_argument("--modes"); b.add_argument("--seasons")
    b.add_argument("--workers", type=int, default=2); b.add_argument("--limit-pages", type=int)
    args = p.parse_args()
    {"survey": survey, "fetch": fetch}[args.cmd](args)


if __name__ == "__main__":
    main()
