#!/usr/bin/env python3
"""Download portrait clips from GokuScraper/seedance-2-prompts-datasets.

Only width < height (1,807 clips). Near-9:16 (abs(w/h - 9/16) <= 0.03, 1,282
clips) are downloaded first, then the remaining portrait clips.

Free Hugging Face downloads only. No paid APIs. Resumable.
Stops if free space on DISK_ROOT would fall below 8 GiB.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import build_hf_headers

REPO = "GokuScraper/seedance-2-prompts-datasets"
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
METADATA = DATA_ROOT / "research/raw/goku_metadata.jsonl"
OUT_DIR = DATA_ROOT / "raw/goku"
VIDEO_DIR = OUT_DIR / "videos"
TREE_CACHE = OUT_DIR / "hf_video_tree.json"
PROGRESS = OUT_DIR / "progress.jsonl"
MANIFEST_PARQUET = OUT_DIR / "manifest.parquet"
MANIFEST_CSV = OUT_DIR / "manifest.csv"
LOG_PATH = OUT_DIR / "logs" / "download.log"
DISK_ROOT = Path(os.environ.get("DISK_ROOT", DATA_ROOT))
MIN_FREE_BYTES = 8 * 1024**3
WORKERS = 4
MAX_STARTS_PER_SEC = 2.0
NEAR_TOL = 0.03  # yields the documented 1,282 near-9:16 clips
TARGET_RATIO = 9 / 16

session_lock = threading.Lock()
log_lock = threading.Lock()
progress_lock = threading.Lock()
rate_lock = threading.Lock()
stop_event = threading.Event()
start_times: list[float] = []


def now_stamp() -> str:
    # Box clock is America/Cambridge_Bay (UTC-7 in December).
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    line = f"{now_stamp()} {msg}"
    with log_lock:
        print(line, flush=True)
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def free_bytes(path: Path = DISK_ROOT) -> int:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def model_label(rec: dict) -> str:
    mi = rec.get("model_info") or {}
    name = (mi.get("name") or "").strip()
    ver = (mi.get("version") or "").strip()
    key = f"{name} {ver}".strip().lower()
    mapping = {
        "seedance 2.0": "Seedance 2.0",
        "seedance 1.0": "Seedance 1.0",
        "gemini-omni 1.0": "Gemini Omni 1.0",
        "kling 3.0": "Kling 3.0",
    }
    return mapping.get(key, f"{name} {ver}".strip() or "unknown")


def is_near_9x16(width: int, height: int) -> bool:
    if height <= 0:
        return False
    return abs((width / height) - TARGET_RATIO) <= NEAR_TOL


def in_5_60s_720p(width: int, height: int, duration: float) -> bool:
    if duration is None or width is None or height is None:
        return False
    return (5.0 <= float(duration) <= 60.0) and min(int(width), int(height)) >= 720


def load_metadata() -> list[dict]:
    rows = []
    with METADATA.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            w = rec["spec"]["width"]
            h = rec["spec"]["height"]
            if w < h:
                rec["_near"] = is_near_9x16(w, h)
                rows.append(rec)
    # near-9:16 first, then other portrait, stable by id
    rows.sort(key=lambda r: (0 if r["_near"] else 1, r["id"]))
    return rows


def load_or_fetch_tree() -> dict:
    if TREE_CACHE.exists():
        tree = json.loads(TREE_CACHE.read_text(encoding="utf-8"))
        if len(tree) > 1000:
            return tree
    api = HfApi()
    tree = {}
    for p in (
        "seedance-2/videos",
        "seedance-2/videos/0",
        "seedance-2/videos/1",
        "seedance-2/videos/2",
    ):
        for item in api.list_repo_tree(
            REPO, repo_type="dataset", path_in_repo=p, recursive=False
        ):
            if item.__class__.__name__ != "RepoFile":
                continue
            sha = item.lfs.sha256 if item.lfs else None
            tree[item.path] = {"size": item.size, "sha256": sha}
    TREE_CACHE.write_text(json.dumps(tree), encoding="utf-8")
    return tree


def resolve_remote(file_name: str, tree: dict) -> tuple[str | None, dict | None]:
    if file_name in tree:
        return file_name, tree[file_name]
    # metadata may say .mp4 while the repo has .webm (seen once)
    stem_path = str(Path(file_name).with_suffix(""))
    for ext in (".webm", ".mov", ".mkv", ".avi"):
        alt = stem_path + ext
        if alt in tree:
            return alt, tree[alt]
    # last resort: match by basename stem
    stem = Path(file_name).stem
    for path in tree:
        if Path(path).stem == stem:
            return path, tree[path]
    return None, None


def wait_for_rate() -> None:
    min_interval = 1.0 / MAX_STARTS_PER_SEC
    with rate_lock:
        now = time.time()
        # drop starts older than 1s window bookkeeping; also cap 5-min burst
        start_times[:] = [t for t in start_times if now - t < 300]
        recent_5min = len(start_times)
        if recent_5min >= 2000:
            sleep_for = 300 - (now - start_times[0]) + 0.5
            if sleep_for > 0:
                time.sleep(sleep_for)
                now = time.time()
        if start_times:
            wait = min_interval - (now - start_times[-1])
            if wait > 0:
                time.sleep(wait)
        start_times.append(time.time())


def ffprobe(path: Path) -> tuple[dict | None, str | None]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size,format_name,bit_rate",
        "-show_entries",
        "stream=index,codec_type,codec_name,width,height,duration,sample_rate,"
        "channels,channel_layout,bit_rate,avg_frame_rate,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return None, f"ffprobe exception: {exc}"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "ffprobe failed").strip()
        return None, err[:500]
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return None, f"ffprobe json: {exc}"
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    vstreams = [s for s in streams if s.get("codec_type") == "video"]
    astreams = [s for s in streams if s.get("codec_type") == "audio"]
    if not vstreams:
        return None, "no video stream"
    vs = vstreams[0]
    try:
        duration = float(fmt.get("duration") or vs.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        return None, "duration missing or zero"
    width = int(vs.get("width") or 0)
    height = int(vs.get("height") or 0)
    if width <= 0 or height <= 0:
        return None, "bad video dimensions"
    fps = None
    afr = vs.get("avg_frame_rate") or ""
    if isinstance(afr, str) and "/" in afr:
        num, den = afr.split("/", 1)
        try:
            if float(den) != 0:
                fps = float(num) / float(den)
        except ValueError:
            fps = None
    audio = astreams[0] if astreams else None
    out = {
        "width": width,
        "height": height,
        "duration": duration,
        "format_name": fmt.get("format_name"),
        "video_codec": vs.get("codec_name"),
        "fps": fps,
        "has_audio": bool(audio),
        "audio_codec": (audio or {}).get("codec_name"),
        "audio_channels": (audio or {}).get("channels"),
        "audio_sample_rate": int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
    }
    return out, None


def download_file(remote_path: str, dest: Path) -> tuple[int, str]:
    """Stream a file to dest (via dest.part). Returns (bytes, sha256 hex)."""
    url = hf_hub_url(REPO, remote_path, repo_type="dataset")
    headers = build_hf_headers()
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    wait_for_rate()
    hasher = hashlib.sha256()
    n = 0
    with requests.get(
        url, headers=headers, stream=True, timeout=(30, 300), allow_redirects=True
    ) as resp:
        if resp.status_code == 429:
            raise RuntimeError("HTTP 429 rate limited")
        if resp.status_code == 404:
            raise FileNotFoundError(f"HTTP 404 {remote_path}")
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                hasher.update(chunk)
                n += len(chunk)
    tmp.replace(dest)
    return n, hasher.hexdigest()


def load_done() -> dict[str, dict]:
    done = {}
    if not PROGRESS.exists():
        return done
    with PROGRESS.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cid = rec.get("clip_id")
            if cid:
                done[cid] = rec
    return done


def append_progress(rec: dict) -> None:
    with progress_lock:
        with PROGRESS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_row(meta: dict, **kwargs) -> dict:
    spec = meta["spec"]
    i18n = meta.get("i18n") or {}
    prompt_en = ((i18n.get("en") or {}).get("p")) or ""
    prompt_zh = ((i18n.get("zh") or {}).get("p")) or meta.get("raw_p") or ""
    width = kwargs.get("width")
    height = kwargs.get("height")
    duration = kwargs.get("duration_s")
    if width is None:
        width = spec["width"]
    if height is None:
        height = spec["height"]
    if duration is None:
        duration = spec.get("duration")
    status = kwargs.get("download_status", "unknown")
    measured = status == "ok" and kwargs.get("probe_ok")
    return {
        "clip_id": meta["id"],
        "file": kwargs.get("file"),
        "hf_path": kwargs.get("hf_path") or meta.get("file_name"),
        "model": model_label(meta),
        "platform": meta.get("platform"),
        "width": width,
        "height": height,
        "duration_s": duration,
        "has_audio": kwargs.get("has_audio"),
        "audio_codec": kwargs.get("audio_codec"),
        "audio_channels": kwargs.get("audio_channels"),
        "audio_sample_rate": kwargs.get("audio_sample_rate"),
        "near_9x16": bool(meta["_near"]),
        "in_5_60s_720p": in_5_60s_720p(width, height, duration) if measured or status == "ok" else in_5_60s_720p(spec["width"], spec["height"], spec.get("duration")),
        "prompt_en": prompt_en,
        "prompt_zh": prompt_zh,
        "source_url": meta.get("sourceLink"),
        "sha256": kwargs.get("sha256"),
        "sha256_expected": kwargs.get("sha256_expected"),
        "bytes": kwargs.get("bytes"),
        "download_status": status,
        "probe_ok": bool(kwargs.get("probe_ok")),
        "format_name": kwargs.get("format_name"),
        "video_codec": kwargs.get("video_codec"),
        "fps": kwargs.get("fps"),
        "meta_width": spec["width"],
        "meta_height": spec["height"],
        "meta_duration": spec.get("duration"),
        "error": kwargs.get("error"),
    }


def process_one(meta: dict, tree: dict) -> dict:
    if stop_event.is_set():
        return build_row(meta, download_status="stopped_disk", error="stopped: free space would fall below 8 GiB")

    clip_id = meta["id"]
    remote, info = resolve_remote(meta["file_name"], tree)
    expected_sha = (info or {}).get("sha256")
    expected_size = (info or {}).get("size") or 0

    if remote is None:
        return build_row(
            meta,
            download_status="missing",
            error=f"not in HF tree: {meta['file_name']}",
        )

    suffix = Path(remote).suffix or ".mp4"
    dest = VIDEO_DIR / f"{clip_id}{suffix}"
    rel = f"videos/{dest.name}"

    # Disk guard before download (skip if a complete good file already exists)
    need_download = True
    if dest.exists() and dest.stat().st_size > 0:
        need_download = False

    if need_download:
        avail = free_bytes()
        reserve = expected_size if expected_size else 80 * 1024 * 1024
        if avail - reserve < MIN_FREE_BYTES:
            stop_event.set()
            return build_row(
                meta,
                hf_path=remote,
                sha256_expected=expected_sha,
                download_status="stopped_disk",
                error=f"free {avail} would drop below 8 GiB (need ~{reserve})",
            )

    last_err = None
    for attempt in (1, 2):
        if stop_event.is_set():
            return build_row(
                meta,
                hf_path=remote,
                file=rel if dest.exists() else None,
                sha256_expected=expected_sha,
                download_status="stopped_disk",
                error="stopped: free space would fall below 8 GiB",
            )
        try:
            if need_download or attempt == 2:
                # On retry, always re-download.
                if dest.exists() and attempt == 2:
                    dest.unlink()
                nbytes, sha = download_file(remote, dest)
                need_download = False
            else:
                hasher = hashlib.sha256()
                nbytes = 0
                with dest.open("rb") as f:
                    while True:
                        chunk = f.read(1024 * 1024)
                        if not chunk:
                            break
                        hasher.update(chunk)
                        nbytes += len(chunk)
                sha = hasher.hexdigest()

            if expected_size and nbytes != expected_size:
                last_err = f"size mismatch got {nbytes} expected {expected_size}"
                need_download = True
                continue
            if expected_sha and sha != expected_sha:
                last_err = "sha256 mismatch"
                need_download = True
                continue

            probe, probe_err = ffprobe(dest)
            if probe is None:
                last_err = probe_err or "ffprobe failed"
                need_download = True
                continue

            return build_row(
                meta,
                file=rel,
                hf_path=remote,
                width=probe["width"],
                height=probe["height"],
                duration_s=round(probe["duration"], 3),
                has_audio=probe["has_audio"],
                audio_codec=probe["audio_codec"],
                audio_channels=probe["audio_channels"],
                audio_sample_rate=probe["audio_sample_rate"],
                sha256=sha,
                sha256_expected=expected_sha,
                bytes=nbytes,
                download_status="ok",
                probe_ok=True,
                format_name=probe["format_name"],
                video_codec=probe["video_codec"],
                fps=probe["fps"],
            )
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            need_download = True
            if "429" in last_err:
                time.sleep(15 * attempt)
            else:
                time.sleep(1.5 * attempt)

    # Failed after retry: drop a broken leftover so it is not mistaken for success.
    if dest.exists():
        try:
            # keep only if we might inspect it; prefer remove to save space
            dest.unlink()
        except OSError:
            pass
    return build_row(
        meta,
        hf_path=remote,
        sha256_expected=expected_sha,
        download_status="failed",
        error=last_err,
        probe_ok=False,
    )


def write_manifest(rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    cols = [
        "clip_id",
        "file",
        "hf_path",
        "model",
        "platform",
        "width",
        "height",
        "duration_s",
        "has_audio",
        "audio_codec",
        "audio_channels",
        "audio_sample_rate",
        "near_9x16",
        "in_5_60s_720p",
        "prompt_en",
        "prompt_zh",
        "source_url",
        "sha256",
        "sha256_expected",
        "bytes",
        "download_status",
        "probe_ok",
        "format_name",
        "video_codec",
        "fps",
        "meta_width",
        "meta_height",
        "meta_duration",
        "error",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df = df[cols]
    # stable order: near first, then clip_id — already in progress arrival; sort now
    # Keep near_9x16 True first to match download priority, then clip_id
    df = df.sort_values(["near_9x16", "clip_id"], ascending=[False, True]).reset_index(drop=True)
    df.to_parquet(MANIFEST_PARQUET, index=False)
    df.to_csv(MANIFEST_CSV, index=False)
    log(f"wrote manifest {MANIFEST_PARQUET} and {MANIFEST_CSV} ({len(df)} rows)")


def summarize(rows: list[dict]) -> None:
    ok = [r for r in rows if r["download_status"] == "ok"]
    failed = [r for r in rows if r["download_status"] == "failed"]
    missing = [r for r in rows if r["download_status"] == "missing"]
    stopped = [r for r in rows if r["download_status"] == "stopped_disk"]
    near_ok = [r for r in ok if r["near_9x16"]]
    other_ok = [r for r in ok if not r["near_9x16"]]
    total_gb = sum((r.get("bytes") or 0) for r in ok) / 1024**3
    log("=== SUMMARY ===")
    log(f"ok={len(ok)}  near-9:16={len(near_ok)}  other_portrait={len(other_ok)}")
    log(f"failed={len(failed)}  missing={len(missing)}  stopped_disk={len(stopped)}")
    log(f"total_gb={total_gb:.2f}  free_gb={free_bytes()/1024**3:.2f}")
    if failed:
        log("failures: " + ", ".join(f"{r['clip_id']} ({r.get('error')})" for r in failed[:20]))
    if missing:
        log("missing: " + ", ".join(r["clip_id"] for r in missing))
    durs = [r["duration_s"] for r in ok if r.get("duration_s") is not None]
    if durs:
        durs_sorted = sorted(durs)
        log(
            "duration_s min={:.2f} median={:.2f} max={:.2f}  in_5_60s_720p={}  has_audio={}".format(
                min(durs),
                durs_sorted[len(durs_sorted) // 2],
                max(durs),
                sum(1 for r in ok if r.get("in_5_60s_720p")),
                sum(1 for r in ok if r.get("has_audio")),
            )
        )
    res = Counter((r["width"], r["height"]) for r in ok)
    log("top resolutions: " + ", ".join(f"{w}x{h}={c}" for (w, h), c in res.most_common(8)))
    log("models: " + ", ".join(f"{m}={c}" for m, c in Counter(r["model"] for r in ok).most_common()))
    log("platforms: " + ", ".join(f"{m}={c}" for m, c in Counter(r["platform"] for r in ok).most_common()))
    audio = Counter(r.get("audio_codec") or "none" for r in ok)
    log("audio_codec: " + ", ".join(f"{m}={c}" for m, c in audio.most_common()))


def main() -> int:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    log(
        f"start portrait download  free_gb={free_bytes()/1024**3:.2f}  "
        f"workers={WORKERS}  token={'yes' if (os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')) else 'no'}"
    )
    rows_meta = load_metadata()
    near_n = sum(1 for r in rows_meta if r["_near"])
    log(f"metadata portrait={len(rows_meta)}  near_9x16={near_n}  other={len(rows_meta)-near_n}")
    tree = load_or_fetch_tree()
    log(f"HF tree entries={len(tree)}")

    expected_bytes = 0
    unresolved = 0
    for rec in rows_meta:
        remote, info = resolve_remote(rec["file_name"], tree)
        if info:
            expected_bytes += info.get("size") or 0
        else:
            unresolved += 1
    log(f"expected_bytes={expected_bytes/1024**3:.2f} GiB  unresolved={unresolved}")
    if free_bytes() - expected_bytes < MIN_FREE_BYTES:
        log("REFUSING TO START: download would leave less than 8 GiB free")
        return 2

    done = load_done()
    todo = []
    kept = []
    for rec in rows_meta:
        prev = done.get(rec["id"])
        if prev and prev.get("download_status") == "ok" and prev.get("file"):
            dest = OUT_DIR / prev["file"]
            if dest.exists() and dest.stat().st_size > 0:
                kept.append(prev)
                continue
        todo.append(rec)
    log(f"already_ok={len(kept)}  todo={len(todo)}")

    results = list(kept)
    if todo:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = {ex.submit(process_one, rec, tree): rec["id"] for rec in todo}
            n_done = 0
            for fut in as_completed(futs):
                cid = futs[fut]
                try:
                    row = fut.result()
                except Exception as exc:
                    log(f"worker crash {cid}: {exc}")
                    row = {
                        "clip_id": cid,
                        "download_status": "failed",
                        "error": f"worker crash: {exc}",
                    }
                append_progress(row)
                results.append(row)
                n_done += 1
                if n_done % 25 == 0 or row["download_status"] not in {"ok"}:
                    log(
                        f"progress {n_done}/{len(todo)}  last={cid}  "
                        f"status={row['download_status']}  free_gb={free_bytes()/1024**3:.2f}"
                    )

    # Rebuild from the latest progress (one row per clip, last write wins)
    latest = load_done()
    final_rows = []
    for rec in rows_meta:
        if rec["id"] in latest:
            final_rows.append(latest[rec["id"]])
        else:
            final_rows.append(
                build_row(rec, download_status="not_attempted", error="not attempted")
            )
    write_manifest(final_rows)
    summarize(final_rows)
    log("done")
    return 0 if all(r.get("download_status") == "ok" for r in final_rows) else 1


if __name__ == "__main__":
    sys.exit(main())
