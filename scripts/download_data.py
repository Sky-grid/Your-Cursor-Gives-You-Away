"""Download the four public datasets from their original sources and unpack them where the scripts expect them.

  findlater  Findlater & Zhang (ASSETS 2020), github.com/leahkf/mouseandtouchinput (CC BY 4.0)
             -> data/findlater/ (alldata/, ParticipantQuestionnaireData N=735.csv, ...)
  sapimouse  Antal, Fejer & Buza (SACI 2021), www.ms.sapientia.ro/~manyi/sapimouse/sapimouse.zip
             -> data/sapimouse/sapimouse/user*/session_*.csv
  dfl        Antal & Denes-Fazakas (SACI 2019), ms.sapientia.ro/~manyi/DFL/User1.zip ... User21.zip
             -> data/dfl/extracted/User*/*.CSV
  bogazici   Yildirim, Kilic & Anarim, Mendeley Data doi:10.17632/w6cxr8yc7p.2 (CC BY 4.0), a split zip of 10 parts
             (about 4.9 GB); file list and SHA-256 hashes come from the Mendeley public API
             -> data/bogazici/extracted/boun-mouse-dynamics-dataset/users/user*/...

The Buffalo dataset (Sun, Ceker & Upadhyaya, WIFS 2016) is not public: request it from the University at Buffalo
under their release agreement, then put the log files in data/buffalo/ or set the environment variable BUFFALO_DIR
(see README.md). This script only prints that reminder.

Downloads are skipped when a file of the expected size already exists. Archives are kept next to the extracted data;
use --delete-archives to remove them after a successful extraction. The Bogazici split zip is read in pure Python
(no 7-Zip needed). Extraction refuses paths that would leave the target folder.

Usage: uv run python -I scripts/download_data.py [findlater sapimouse dfl bogazici | all] [--delete-archives]
"""

import argparse
import hashlib
import io
import json
import shutil
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
UA = {"User-Agent": "mouse-privacy-study-downloader"}
FINDLATER_ZIP = "https://codeload.github.com/leahkf/mouseandtouchinput/zip/refs/heads/master"
SAPIMOUSE_ZIP = "https://www.ms.sapientia.ro/~manyi/sapimouse/sapimouse.zip"
DFL_ZIP = "https://ms.sapientia.ro/~manyi/DFL/User{}.zip"
DFL_USERS = range(1, 22)
BOGAZICI_API = "https://data.mendeley.com/public-api/datasets/w6cxr8yc7p/files?folder_id=root&version=2"


# ---------------------------------------------------------------- download
def download(url: str, dest: Path, size: int | None = None, sha256: str | None = None) -> Path:
    if dest.exists() and (size is None or dest.stat().st_size == size) and (sha256 is None or digest(dest) == sha256):
        print(f"  have {dest.relative_to(ROOT)}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0) or size
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                bar.update(len(chunk))
    if size is not None and tmp.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: got {tmp.stat().st_size} bytes, expected {size}")
    if sha256 is not None and digest(tmp) != sha256:
        raise RuntimeError(f"{dest.name}: SHA-256 mismatch")
    tmp.replace(dest)
    return dest


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- extraction
def safe_extract(zf: zipfile.ZipFile, target: Path, strip: str = "", members: list | None = None) -> int:
    """Extract members below `target`, removing the prefix `strip`; refuses absolute paths and '..'."""
    target = target.resolve()
    count = 0
    for info in tqdm(members or zf.infolist(), desc=f"extract -> {target.relative_to(ROOT)}", unit="file"):
        name = info.filename
        if strip:
            if not name.startswith(strip):
                continue
            name = name[len(strip):]
        if not name or name.endswith("/"):
            continue
        dest = (target / name).resolve()
        if target not in dest.parents:
            raise RuntimeError(f"unsafe path in archive: {info.filename}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, dest.open("wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)
        count += 1
    return count


class MultiPart(io.RawIOBase):
    """Read-only, seekable concatenation of the parts of a split zip (.z01 ... .zip)."""

    def __init__(self, parts: list[Path]) -> None:
        self.files = [p.open("rb") for p in parts]
        self.sizes = [p.stat().st_size for p in parts]
        self.starts = [sum(self.sizes[:i]) for i in range(len(parts))]
        self.total, self.pos = sum(self.sizes), 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.total + offset}[whence]
        return self.pos

    def readinto(self, buffer) -> int:
        done = 0
        while done < len(buffer) and self.pos < self.total:
            i = max(j for j, s in enumerate(self.starts) if s <= self.pos)
            f = self.files[i]
            f.seek(self.pos - self.starts[i])
            chunk = f.read(min(len(buffer) - done, self.sizes[i] - (self.pos - self.starts[i])))
            buffer[done:done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done

    def close(self) -> None:
        for f in self.files:
            f.close()
        super().close()


def _end64_any_disk(fpin, offset, endrec):
    """zipfile._EndRecData64 without its refusal of multi-disk archives (the parts are concatenated by MultiPart)."""
    try:
        fpin.seek(offset - zipfile.sizeEndCentDir64Locator, 2)
    except OSError:
        return endrec
    data = fpin.read(zipfile.sizeEndCentDir64Locator)
    if len(data) != zipfile.sizeEndCentDir64Locator:
        return endrec
    sig, _diskno, _reloff, _disks = struct.unpack(zipfile.structEndArchive64Locator, data)
    if sig != zipfile.stringEndArchive64Locator:
        return endrec
    fpin.seek(offset - zipfile.sizeEndCentDir64Locator - zipfile.sizeEndCentDir64, 2)
    data = fpin.read(zipfile.sizeEndCentDir64)
    if len(data) != zipfile.sizeEndCentDir64:
        return endrec
    (sig, _sz, _cv, _rv, disk_num, disk_dir, dircount, dircount2, dirsize, diroffset) = struct.unpack(
        zipfile.structEndArchive64, data)
    if sig != zipfile.stringEndArchive64:
        return endrec
    endrec[zipfile._ECD_SIGNATURE] = sig
    endrec[zipfile._ECD_DISK_NUMBER] = disk_num
    endrec[zipfile._ECD_DISK_START] = disk_dir
    endrec[zipfile._ECD_ENTRIES_THIS_DISK] = dircount
    endrec[zipfile._ECD_ENTRIES_TOTAL] = dircount2
    endrec[zipfile._ECD_SIZE] = dirsize
    endrec[zipfile._ECD_OFFSET] = diroffset
    return endrec


def open_split_zip(parts: list[Path]) -> zipfile.ZipFile:
    """Open a split zip whose central directory is on the last part; entry offsets are made absolute."""
    stream = MultiPart(parts)
    original = zipfile._EndRecData64
    zipfile._EndRecData64 = _end64_any_disk
    try:
        zf = zipfile.ZipFile(io.BufferedReader(stream, 1 << 20))
    finally:
        zipfile._EndRecData64 = original
    last = len(parts) - 1
    for info in zf.infolist():
        info.header_offset += stream.starts[info.volume] - stream.starts[last]
        stream.seek(info.header_offset)
        if stream.read(4) != b"PK\x03\x04":
            raise RuntimeError(f"split zip: bad local header for {info.filename}")
    # Python >= 3.12 bounds each entry by the next entry's offset (overlap check); recompute with absolute offsets.
    ordered = sorted(zf.infolist(), key=lambda i: i.header_offset)
    for this, nxt in zip(ordered, ordered[1:]):
        this._end_offset = nxt.header_offset
    ordered[-1]._end_offset = zf.start_dir
    return zf


# ---------------------------------------------------------------- datasets
def findlater(args) -> None:
    target = DATA / "findlater"
    archive = download(FINDLATER_ZIP, DATA / "archives" / "mouseandtouchinput-master.zip")
    with zipfile.ZipFile(archive) as zf:
        n = safe_extract(zf, target, strip="mouseandtouchinput-master/")
    print(f"findlater: {n} files in {target.relative_to(ROOT)}")
    if args.delete_archives:
        archive.unlink()


def sapimouse(args) -> None:
    target = DATA / "sapimouse"
    archive = download(SAPIMOUSE_ZIP, target / "sapimouse.zip")
    with zipfile.ZipFile(archive) as zf:
        n = safe_extract(zf, target)
    print(f"sapimouse: {n} files in {(target / 'sapimouse').relative_to(ROOT)}")
    if args.delete_archives:
        archive.unlink()


def dfl(args) -> None:
    target = DATA / "dfl"
    n = 0
    for user in DFL_USERS:
        archive = download(DFL_ZIP.format(user), target / f"User{user}.zip")
        with zipfile.ZipFile(archive) as zf:
            n += safe_extract(zf, target / "extracted")
        if args.delete_archives:
            archive.unlink()
    print(f"dfl: {n} files in {(target / 'extracted').relative_to(ROOT)}")


def bogazici(args) -> None:
    target = DATA / "bogazici"
    with urllib.request.urlopen(urllib.request.Request(BOGAZICI_API, headers=UA), timeout=60) as resp:
        listing = json.load(resp)
    parts = []
    for item in sorted(listing, key=lambda f: f["filename"]):
        meta = item["content_details"]
        parts.append(download(meta["download_url"], target / item["filename"], int(meta["size"]), meta["sha256_hash"]))
    # .z01 ... .z09 first, the .zip (central directory) last
    parts = sorted(p for p in parts if p.suffix != ".zip") + [p for p in parts if p.suffix == ".zip"]
    zf = open_split_zip(parts)
    members = zf.infolist()
    if args.training_only:
        members = [m for m in members if "/training/" in m.filename]
    n = safe_extract(zf, target / "extracted", members=members)
    zf.close()
    print(f"bogazici: {n} files in {(target / 'extracted').relative_to(ROOT)}")
    if args.delete_archives:
        for p in parts:
            p.unlink()


DATASETS = {"findlater": findlater, "sapimouse": sapimouse, "dfl": dfl, "bogazici": bogazici}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("datasets", nargs="*", default=["all"], choices=[*DATASETS, "all"])
    parser.add_argument("--delete-archives", action="store_true", help="remove downloaded archives after extraction")
    parser.add_argument("--training-only", action="store_true",
                        help="Bogazici: extract only users/*/training (all that the scripts use)")
    args = parser.parse_args()
    names = list(DATASETS) if "all" in args.datasets else args.datasets
    for name in names:
        print(f"== {name}")
        DATASETS[name](args)
    print("Buffalo is not public: request it from the University at Buffalo and put the logs in data/buffalo/ "
          "(or set BUFFALO_DIR). See README.md.", file=sys.stderr)


if __name__ == "__main__":
    main()
