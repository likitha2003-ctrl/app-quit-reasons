"""Download MHARD from Zenodo in parallel chunks and verify its checksum."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://zenodo.org/api/records/22863690/files/MHARD_dataset.csv/content"
SIZE = 79_390_114
MD5 = "1f32436b5287db178e26d71db91f77aa"
TARGET = Path("data/MHARD_dataset.csv")
CHUNK = 5_000_000


def _fetch(start: int, folder: Path) -> Path:
    """Download one chunk, keeping what earlier attempts already got."""
    end = min(start + CHUNK, SIZE)
    part = folder / f"part-{start:09d}"
    for attempt in range(6):
        have = part.stat().st_size if part.exists() else 0
        if have == end - start:
            return part
        try:
            request = Request(URL, headers={"Range": f"bytes={start + have}-{end - 1}"})
            with urlopen(request, timeout=60) as response, part.open("ab") as out:
                if response.status != 206:
                    raise RuntimeError("server ignored the byte range")
                while block := response.read(1 << 16):
                    out.write(block)
        except OSError:
            time.sleep(2**attempt)
    if part.exists() and part.stat().st_size == end - start:
        return part
    raise RuntimeError(f"chunk at byte {start} failed; run the command again to resume")


def download(target: Path = TARGET) -> Path:
    """Return the path of a verified copy of the dataset, downloading it if needed."""
    if target.exists() and target.stat().st_size == SIZE:
        return target
    folder = target.parent / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(lambda s: _fetch(s, folder), range(0, SIZE, CHUNK)))
    temporary = target.with_suffix(".tmp")
    digest = hashlib.md5()
    with temporary.open("wb") as out:
        for part in parts:
            data = part.read_bytes()
            digest.update(data)
            out.write(data)
    if digest.hexdigest() != MD5:
        raise ValueError("checksum mismatch: delete data/parts and try again")
    temporary.replace(target)
    for part in parts:
        part.unlink()
    folder.rmdir()
    return target


if __name__ == "__main__":
    print(download())
