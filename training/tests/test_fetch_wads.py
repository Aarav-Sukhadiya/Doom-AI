"""The map-pack downloader: it covers every pack realmaps reads, and never extracts outside the pack folder."""

import zipfile

import pytest

from doomai import fetch_wads, realmaps


def test_every_realmaps_pack_can_be_fetched():
    assert set(realmaps.PACKS) <= set(fetch_wads.PACKS)
    for rel, size, digest in fetch_wads.PACKS.values():
        assert rel.endswith(".zip") and size > 0 and len(digest) == 64


@pytest.mark.parametrize("name", ["../evil.wad", "sub/dir.wad", "..\\evil.wad"])
def test_extract_refuses_paths(tmp_path, name):
    z = tmp_path / "p.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(name, b"x")
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ValueError):
        fetch_wads.extract(z, dest)
    assert not any(tmp_path.rglob("evil.wad"))


def test_extract_flat_zip(tmp_path):
    z = tmp_path / "p.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("MAPS.WAD", b"PWAD")
        f.writestr("readme.txt", b"hi")
    dest = tmp_path / "out"
    dest.mkdir()
    assert sorted(fetch_wads.extract(z, dest)) == ["MAPS.WAD", "readme.txt"]
    assert (dest / "MAPS.WAD").read_bytes() == b"PWAD"
