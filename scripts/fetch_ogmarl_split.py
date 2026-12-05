#!/usr/bin/env python3
"""Fetch a single split of an OG-MARL core vault zip with HTTP range requests.

The full core/smac_v1/<map>.zip archive carries every split of the map
(e.g. 3s5z_vs_3s6z ships Good / Medium / Poor, ~2.95 GB compressed), but the
vault loader only ever opens one uid directory, so downloading the whole
archive wastes hours on the rate-limited HF mirror.  This helper reads the zip
central directory over HTTP Range, then downloads only the byte span that
covers <map>.vlt/<split>/ and unpacks it with CRC checks.

Usage:
    python scripts/fetch_ogmarl_split.py 3s5z_vs_3s6z Medium
    python scripts/fetch_ogmarl_split.py 3s5z_vs_3s6z Medium --dry-run

Output:
    vaults/og_marl/smac_v1/<map>.vlt/<split>/{metadata.json,manifest.ocdbt,d/*}
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
BASE = f"{ENDPOINT}/datasets/InstaDeepAI/og-marl/resolve/main/core/smac_v1"
ROOT = Path(__file__).resolve().parents[1]
VAULT_ROOT = ROOT / "vaults" / "og_marl" / "smac_v1"
WORK = ROOT / "vaults" / "tmp" / "ogmarl_range"
BLOCK = 1 << 18
WORKERS = 4


def log(msg: str) -> None:
    print(f"=== [{time.strftime('%F %T')}] {msg}", flush=True)


def resolve_url(map_name: str):
    url = f"{BASE}/{map_name}.zip"
    for attempt in range(20):
        proc = subprocess.run(
            ["curl", "-sIL", "--max-time", "60", url],
            capture_output=True,
            text=True,
        )
        location = ""
        length = 0
        for line in proc.stdout.splitlines():
            low = line.lower()
            if low.startswith("location:"):
                location = line.split(":", 1)[1].strip()
            if low.startswith("content-length:"):
                length = int(line.split(":", 1)[1].strip())
        if location and length:
            return location, length
        log(f"resolve attempt {attempt + 1} failed; sleeping")
        time.sleep(15)
    raise RuntimeError("could not resolve signed HF URL")


def curl_range(url: str, start: int, end: int, out: Path) -> None:
    expected = end - start + 1
    part = out.with_suffix(out.suffix + ".part")
    for attempt in range(120):
        if attempt and attempt % 5 == 0:
            url = resolve_url(url)[0]
        part.unlink(missing_ok=True)
        with open(part, "wb") as handle:
            proc = subprocess.run(
                [
                    "curl", "-s", "--fail", "--http1.1",
                    "--retry", "3", "--retry-delay", "5", "--retry-all-errors",
                    "--connect-timeout", "15", "--speed-limit", "1024", "--speed-time", "10",
                    "--max-time", "180",
                    "-r", f"{start}-{end}", url,
                ],
                stdout=handle,
                stderr=subprocess.DEVNULL,
            )
        if proc.returncode == 0 and part.exists() and part.stat().st_size == expected:
            os.replace(part, out)
            return
        time.sleep(min(5 + 5 * attempt, 45))
    raise RuntimeError(f"range {start}-{end} failed")


def curl_bytes(url: str, start: int, end: int) -> bytes:
    out = WORK / f"meta_{start}_{end}.bin"
    curl_range(url, start, end, out)
    return out.read_bytes()


def parse_central_directory(buf: bytes) -> list:
    entries = []
    pos = 0
    while pos + 4 <= len(buf) and buf[pos:pos + 4] == b"PK\x01\x02":
        (_s, _v, _n, _f, method, _mt, _md, crc, csize, usize,
         nlen, elen, clen, _disk, _ia, _ea, lho) = struct.unpack_from(
            "<IHHHHHHIIIHHHHHII", buf, pos
        )
        name = buf[pos + 46:pos + 46 + nlen].decode("utf-8")
        entries.append(
            dict(name=name, method=method, crc=crc, csize=csize, usize=usize,
                 nlen=nlen, elen=elen, lho=lho)
        )
        pos += 46 + nlen + elen + clen
    return entries


def read_central_directory(url: str, size: int) -> list:
    tail_len = min(65536, size)
    tail = curl_bytes(url, size - tail_len, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("zip EOCD not found")
    _n_total, cd_size, cd_off = struct.unpack_from("<HII", tail, i + 10)
    log(f"central directory at {cd_off} size {cd_size}")
    buf = curl_bytes(url, cd_off, cd_off + cd_size - 1)
    return parse_central_directory(buf)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("map_name", nargs="?", default="3s5z_vs_3s6z")
    parser.add_argument("split", nargs="?", default="Medium")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the download plan and exit")
    args = parser.parse_args()

    map_name = args.map_name
    split = args.split
    vault_dir = VAULT_ROOT / f"{map_name}.vlt"
    if (vault_dir / split / "metadata.json").is_file():
        log(f"already present: {vault_dir / split}")
        return 0
    WORK.mkdir(parents=True, exist_ok=True)
    vault_dir.parent.mkdir(parents=True, exist_ok=True)

    url, size = resolve_url(map_name)
    log(f"{map_name}.zip resolved: {size / 1e6:.1f} MB")
    entries = read_central_directory(url, size)
    prefix = f"{map_name}.vlt/{split}/"
    selected = [e for e in entries if e["name"].startswith(prefix)]
    if not selected:
        splits = sorted({e["name"].split("/")[1] for e in entries if "/" in e["name"]})
        raise RuntimeError(f"no entries under {prefix}; archive splits: {splits}")
    chunks = [e for e in selected if "/d/" in e["name"] and e["csize"] > 0]
    span_start = min(e["lho"] for e in chunks)
    span_end = min(
        size - 1,
        max(e["lho"] + 30 + e["nlen"] + e["elen"] + e["csize"] for e in chunks) + 65536,
    )
    total = span_end - span_start + 1
    log(f"{split}: files={len(selected)} chunks={len(chunks)} "
        f"span={span_start}-{span_end} ({total / 2**20:.1f} MiB)")
    if args.dry_run:
        return 0

    span_path = WORK / f"{map_name}_{split}_span.bin"
    if span_path.exists() and span_path.stat().st_size != total:
        span_path.unlink()
    if not span_path.exists():
        span_path.touch()
        os.truncate(span_path, total)

    n_blocks = (total + BLOCK - 1) // BLOCK
    done = 0
    t0 = time.time()
    lock = threading.Lock()

    def fetch_block(i: int) -> None:
        nonlocal done
        out = WORK / f"block_{i:05d}.bin"
        b0 = span_start + i * BLOCK
        b1 = min(span_end, b0 + BLOCK - 1)
        expected = b1 - b0 + 1
        # A block that is already on disk from an earlier attempt is reused, so an
        # interrupted download continues instead of starting over.
        if not (out.exists() and out.stat().st_size == expected):
            curl_range(url, b0, b1, out)
        with lock:
            with open(span_path, "r+b") as handle:
                handle.seek(i * BLOCK)
                handle.write(out.read_bytes())
            done += 1
            rate = (done * BLOCK) / max(time.time() - t0, 1) / 1024
            log(f"blocks {done}/{n_blocks} ~{(done * BLOCK) / 2**20:.1f} MiB "
                f"at {rate:.0f} KiB/s")

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(fetch_block, range(n_blocks)))

    for stale in WORK.glob("block_*.bin"):
        stale.unlink()

    span = span_path.read_bytes()
    tmp_vault = WORK / f"{map_name}.vlt"
    if tmp_vault.exists():
        shutil.rmtree(tmp_vault)
    for e in selected:
        dest = tmp_vault / Path(e["name"]).relative_to(f"{map_name}.vlt")
        if e["name"].endswith("/"):
            dest.mkdir(parents=True, exist_ok=True)
            continue
        if span_start <= e["lho"] <= span_end:
            buf, base = span, span_start
        else:
            end = min(
                size - 1,
                e["lho"] + 30 + e["nlen"] + e["elen"] + e["csize"] + 512,
            )
            buf, base = curl_bytes(url, e["lho"], end), e["lho"]
        rel = e["lho"] - base
        if buf[rel:rel + 4] != b"PK\x03\x04":
            raise RuntimeError(f"bad local header for {e['name']}")
        nlen, elen = struct.unpack_from("<HH", buf, rel + 26)
        data_off = rel + 30 + nlen + elen
        comp = buf[data_off:data_off + e["csize"]]
        if e["method"] == 0:
            raw = comp
        elif e["method"] == 8:
            raw = zlib.decompress(comp, -15)
        else:
            raise RuntimeError(f"unsupported compression method {e['method']}")
        if zlib.crc32(raw) & 0xFFFFFFFF != e["crc"]:
            raise RuntimeError(f"CRC mismatch for {e['name']}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    target = vault_dir / split
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp_vault / split), str(target))
    span_path.unlink()
    log(f"vault split ready: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
