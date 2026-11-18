"""Fetch official ZIP members by byte range, verify CRC, decode two interior 2-second windows."""

import argparse
import re
import concurrent.futures
import io
from pathlib import Path
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import zlib
import numpy as np

D = Path(__file__).resolve().parent
URL = "https://people.csail.mit.edu/klbouman/pw/data/materialproperties/"


def fetch(url, span=None):
    args = ["curl", "-fLsS", "--retry", "2", "--max-time", "300"]
    if span:
        args += ["--range", span]
    return subprocess.check_output(args + [url])


def members():
    entries = []
    data = fetch(URL + "videos.zip", "-65536")
    pos = 0
    while (i := data.find(b"PK\x01\x02", pos)) >= 0:
        h = struct.unpack_from("<4s6H3I5H2I", data, i)
        name = data[i + 46 : i + 46 + h[10]].decode()
        pos = i + 46 + h[10] + h[11] + h[12]
        extra = data[i + 46 + h[10] : i + 46 + h[10] + h[11]]
        off = h[-1]
        if off == 0xFFFFFFFF:
            while extra:
                tag, n = struct.unpack_from("<HH", extra)
                if tag == 1:
                    off = struct.unpack_from("<Q", extra, 4)[0]
                    break
                extra = extra[4 + n :]
        if name.startswith("cloth") and name.endswith(".mp4"):
            entries.append((name, off, h[8], h[7]))
    return entries


def decode(entry, ffmpeg, cache):
    name, offset, size, crc = entry
    output = cache / (name + ".npy")
    if output.exists():
        try:
            saved = np.load(output, mmap_mode="r")
            if saved.shape == (2, 48, 128, 128, 3) and saved.dtype == np.uint8:
                return
        except (ValueError, EOFError, OSError):
            pass
    with tempfile.TemporaryDirectory() as tmp:
        header = fetch(URL + "videos.zip", f"{offset}-{offset + 29}")
        if header[:4] != b"PK\x03\x04":
            raise ValueError(name)
        a, b = struct.unpack_from("<HH", header, 26)
        start = offset + 30 + a + b
        args = [
            "curl",
            "-fLsS",
            "--retry",
            "2",
            "--max-time",
            "360",
            "--range",
            f"{start}-{start + size - 1}",
            URL + "videos.zip",
        ]
        file = Path(tmp) / name
        digest = 0
        consumed = 0
        stream = zlib.decompressobj(-15)
        with (
            subprocess.Popen(args, stdout=subprocess.PIPE) as proc,
            file.open("wb") as out,
        ):
            while chunk := proc.stdout.read(1 << 20):
                consumed += len(chunk)
                decoded = stream.decompress(chunk)
                out.write(decoded)
                digest = zlib.crc32(decoded, digest)
            if proc.wait() != 0 or consumed != size or digest != crc or not stream.eof:
                raise ValueError("archive integrity: " + name)
        info = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", str(file)], capture_output=True
        ).stderr.decode("utf8", errors="replace")
        hh, mm, ss = re.search(r"Duration: (\d+):(\d+):([0-9.]+)", info).groups()
        duration = 3600 * int(hh) + 60 * int(mm) + float(ss)
        windows = []
        for fraction in (0.4, 0.7):
            cmd = [
                ffmpeg,
                "-loglevel",
                "error",
                "-ss",
                str(duration * fraction),
                "-i",
                str(file),
                "-threads",
                "1",
                "-vf",
                "fps=24,scale=128:128",
                "-frames:v",
                "48",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ]
            frames = np.frombuffer(subprocess.check_output(cmd), dtype="uint8").reshape(
                -1, 128, 128, 3
            )
            if len(frames) != 48:
                raise ValueError("short video " + name)
            windows.append(frames)
        with tempfile.NamedTemporaryFile(
            dir=cache, suffix=".npy", delete=False
        ) as temp_output:
            np.save(temp_output, windows)
        Path(temp_output.name).replace(output)
        print(name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    cache = args.cache
    cache.mkdir(exist_ok=True, parents=True)
    entries = members()
    if len(entries) != 90:
        raise ValueError(f"found {len(entries)}")
    raw = zipfile.ZipFile(io.BytesIO(fetch(URL + "material_properties.zip")))
    book = zipfile.ZipFile(
        io.BytesIO(
            raw.read(
                next(
                    n
                    for n in raw.namelist()
                    if n.endswith("matprop.xlsx") and not n.startswith("__MACOSX")
                )
            )
        )
    )
    rows = ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")[1:]
    labels = []
    for row in rows:
        fields = {c.attrib["r"][0]: c.findtext("{*}v") for c in row}
        if all(fields.get(k) for k in ("A", "C", "F")):
            labels.append([float(fields[k]) for k in ("A", "C", "F")])
    np.save(cache / "labels.npy", labels)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda e: decode(e, args.ffmpeg, cache), entries))


if __name__ == "__main__":
    main()
