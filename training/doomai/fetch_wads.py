"""Download the community map packs doomai.realmaps and doomai.pool read, from the idgames archive.

The packs are third-party files, so they are not stored in this repository: this rebuilds DOOM_WADS
(default ~/Projects/Python_Projects/doom-wads) as <pack>/<pack>.zip plus the zip's files. Every zip is checked
against the size and SHA-256 recorded here before anything is extracted; a pack already on disk with a matching
zip is left alone.

    python -m doomai.fetch_wads              # every pack
    python -m doomai.fetch_wads scythe av    # just these
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from doomai.realmaps import WAD_ROOT

MIRRORS = (
    "https://youfailit.net/pub/idgames",
    "https://www.quaddicted.com/files/idgames",
    "https://ftpmirror1.infania.net/pub/idgames",
)
# pack -> (path in the idgames archive, size in bytes, sha256)
PACKS = {
    "1monster": ("levels/doom2/megawads/1monster.zip", 7534269, "c71ea478236894a19a6d6081a1aa057b3a9f4445b88014b27af43ecaa6259037"),
    "av": ("levels/doom2/megawads/av.zip", 9041333, "5c5382cc50b565946b6725b3058cc1fdefe7367ee3067808068900117aabf8fc"),
    "d2reload": ("levels/doom2/megawads/d2reload.zip", 4375631, "a1c215cec2013e972f4d52cb409a58203f576860f42398416d755f441b4019f4"),
    "d2twid": ("levels/doom2/megawads/d2twid.zip", 1964344, "e5ef240143640e537ab5b47239967ec9e70ba84a314ee40d3a2acb66757aed32"),
    "gd": ("levels/doom2/Ports/megawads/gd.zip", 8832905, "48accac85af296534565e4c6cbc4cb7312e70756012c327b3d7c1c14c9872dc9"),
    "requiem": ("levels/doom2/megawads/requiem.zip", 3987788, "36c5e5a6f49203259479c943abc5c9f3369602e101ee9e36d49db59494b36c17"),
    "scythe": ("levels/doom2/megawads/scythe.zip", 2086863, "a38246e005b4675d1f91474cd8dd93f4da016c4a22b1169dcede2608d72f6e99"),
    "scythe2": ("levels/doom2/Ports/megawads/scythe2.zip", 10584383, "0d5c1ab9d0152f5f1cf7a0d4ca2f41f5a6ac2986fa6ee850504d1d49e020cd8d"),
    # Validation only (doomai.realmaps.VALIDATION_PACKS):
    "1klinecp": ("levels/doom2/megawads/1klinecp.zip", 2216109, "775e2f52dc6638b575c4cc4192a3c5f3898e7841be77e003b7dbe4d3872540d8"),
    "d2ino": ("levels/doom2/megawads/d2ino.zip", 6666460, "cf584f4617395fc649fd3dd7c8c7d32a3c0246883aef06d1cc63c57b6ba84d64"),
    "intercep": ("levels/doom2/megawads/intercep.zip", 3900355, "07b6a762bec739378fb56b12283e5e3f00d1e14d9aa4d6da1beddc603cb8a35d"),
    "ksutra": ("levels/doom2/megawads/ksutra.zip", 5033142, "d4dd21e41633f497bdb1cf4ec6ed8c96d1065ce30430b96a57f7914f1506ee65"),
    "rebirth": ("levels/doom2/megawads/rebirth.zip", 2830239, "df36dd59750ebbc6a04b50907d97bc4bd48e104ff3f76da9bed0ea1f6fe846cd"),
    "reverie": ("levels/doom2/megawads/reverie.zip", 4249440, "0e81809597c9119121ecb67fffb3eff8acd8fdae327ae3867e4d2df6de5eb009"),
    "vigor": ("levels/doom2/megawads/vigor.zip", 2034750, "7efb59dea91ba00e5d4d0784e13e0768dd0ad935d40ae115159488a59412dd97"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified(path: Path, size: int, digest: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256(path) == digest


def extract(zip_path: Path, dest: Path) -> list[str]:
    """Extract every file of the zip flat into dest; refuses names that would land outside it."""
    names = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if "/" in name or "\\" in name or name in ("", ".", ".."):  # the packs are flat zips: no folders at all
                raise ValueError(f"unsafe name in {zip_path.name}: {info.filename!r}")
            (dest / name).write_bytes(z.read(info))
            names.append(name)
    return names


def fetch(pack: str, root: Path = WAD_ROOT) -> str:
    rel, size, digest = PACKS[pack]
    dest = root / pack
    zip_path = dest / Path(rel).name
    if verified(zip_path, size, digest):
        return "already there"
    dest.mkdir(parents=True, exist_ok=True)
    errors = []
    for mirror in MIRRORS:
        with tempfile.NamedTemporaryFile(dir=dest, suffix=".part", delete=False) as tmp:
            part = Path(tmp.name)
        try:
            req = urllib.request.Request(f"{mirror}/{rel}", headers={"User-Agent": "doomai-fetch-wads"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
            if not verified(part, size, digest):
                raise ValueError("size or SHA-256 does not match")
            part.replace(zip_path)
            return f"downloaded from {mirror}; extracted {', '.join(extract(zip_path, dest))}"
        except Exception as e:  # try the next mirror
            errors.append(f"{mirror}: {e}")
        finally:
            part.unlink(missing_ok=True)
    raise RuntimeError(f"{pack}: every mirror failed\n  " + "\n  ".join(errors))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("packs", nargs="*", metavar="PACK", help=f"default: all of {', '.join(PACKS)}")
    args = p.parse_args(argv)
    unknown = [k for k in args.packs if k not in PACKS]
    if unknown:
        p.error(f"unknown pack(s) {unknown}; choose from {list(PACKS)}")
    args.packs = args.packs or list(PACKS)
    failed = 0
    for pack in args.packs:
        try:
            print(f"{pack}: {fetch(pack)}", flush=True)
        except RuntimeError as e:
            print(e, file=sys.stderr, flush=True)
            failed += 1
    print(f"packs in {WAD_ROOT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
