"""Guard physical/library corrections and the paths used by downstream tools."""

import json
from pathlib import Path
import struct

import pytest

from hammer.tech import Library
from hammer.technology.sky130 import io_collateral as io
from hammer.technology.sky130.lvs_netlists import spice_subcircuits
from hammer.technology.sky130.lvs_translate import instance, logical_lines


def source_fixture():
    return (Path(__file__).parent / "fixtures/sky130-clamped2.cdl").read_text()


def test_cdl_repairs_qualified_views_preserving_other_definitions_and_originals():
    core = ".subckt core a b\nR0 a b real_resistor w=1 l=2\n.ends\n"
    original = source_fixture() + core
    revised, changes = io.patch_clamped2_cdl(original)
    assert core in revised and {c["cell"] for c in changes} == {io.POWER, io.GROUND}
    for block in spice_subcircuits(revised):
        if block.name not in {io.POWER, io.GROUND}:
            continue
        call, = [line for line in logical_lines(revised[block.start:block.end]) if line.startswith("X")]
        positional, params = instance(call)
        assert params == {}
        # Independently named in upstream Verilog: diode to VSSIO; both returns VSSD.
        assert positional[3] == "VSSIO" and positional[11:13] == ["VSSD", "VSSD"]
        if block.name == io.GROUND:
            assert positional[8:11] == ["VSSA", "PADISOL", "PADISOR"]
    again, metadata = io.patch_clamped2_cdl(revised)
    assert again == revised and all(c["already_corrected"] for c in metadata)
    with pytest.raises(ValueError, match="Unqualified clamped2 CDL revision"):
        io.patch_clamped2_cdl(original.replace("VCCD_PAD", "NEW_PAD"))
    assert io.patch_clamped2_cdl(core) == (core, [])


def rec(kind, payload=b"", datatype=0):
    return struct.pack(">HBB", len(payload) + 4, kind, datatype) + payload


def string(kind, text):
    data = text.encode()
    return rec(kind, data + b"\0" * (len(data) % 2), 6)


def ref(master, y=0):
    return (rec(10) + string(18, master) + rec(16, struct.pack(">ii", 0, y), 3)
            + rec(43, struct.pack(">h", 7), 2) + string(44, "retain-property") + rec(17))


def cell(name, content=b""):
    return rec(5, bytes(24), 2) + string(6, name) + content + rec(7)


@pytest.fixture
def qualified_gds(monkeypatch):
    plain = io.PREFIX + "vssd_lvc_clamped_pad"
    overlay = io.PREFIX + "lvc_vccd_overlay"
    parts = {
        io.GROUND: cell(io.GROUND, ref("sky130_fd_io__top_ground_lvc_wpad", -35)),
        io.POWER: cell(io.POWER, ref(overlay)),
        plain: cell(plain, ref("sky130_fd_io__overlay_vssd_lvc", -35)),
        overlay: cell(overlay, string(44, "unchanged-geometry")),
        "unrelated": cell("unrelated", string(44, "do-not-touch")),
    }
    added = ref("sky130_fd_io__overlay_vssd_lvc", -35) + ref(overlay)
    fixed = parts[io.GROUND][:-4] + added + rec(7)
    signatures = {name: (io.gds_cell_digest(parts[name]),) for name in [io.GROUND, io.POWER, plain, overlay]}
    signatures[io.GROUND] += (io.gds_cell_digest(fixed),)
    monkeypatch.setattr(io, "GDS_REVISIONS", signatures)
    data = rec(0, struct.pack(">h", 600), 2) + b"".join(parts.values()) + rec(4)
    return data, fixed


def test_gds_restores_only_missing_references_and_preserves_raw_properties(qualified_gds):
    original, fixed = qualified_gds
    revised, changes = io.patch_clamped2_gds(original)
    before, after = io.gds_cells(original), io.gds_cells(revised)
    assert after[io.GROUND] == fixed
    assert all(before[name] == after[name] for name in before if name != io.GROUND)
    assert revised == original.replace(before[io.GROUND], fixed)
    references = io.gds_references(after[io.GROUND])
    assert set(references) == {"sky130_fd_io__top_ground_lvc_wpad", "sky130_fd_io__overlay_vssd_lvc",
                               io.PREFIX + "lvc_vccd_overlay"}
    assert references["sky130_fd_io__overlay_vssd_lvc"] == ref("sky130_fd_io__overlay_vssd_lvc", -35)
    assert not changes["already_corrected"]
    again, metadata = io.patch_clamped2_gds(revised)
    assert again == revised and metadata["already_corrected"]
    with pytest.raises(ValueError, match="Unqualified clamped2 GDS revision"):
        io.patch_clamped2_gds(original.replace(b"unchanged-geometry", b"different-geometry"))
    with pytest.raises(ValueError, match="Invalid/truncated"):
        list(io.gds_records(b"\0\x10\x05\x02"))


def test_cache_redirects_all_corner_entries_idempotently_and_keeps_pdk_read_only(tmp_path, qualified_gds):
    original_gds, _ = qualified_gds
    source = tmp_path / "pdk"
    source.mkdir()
    cdl, gds = source / "sky130_ef_io.cdl", source / "sky130_ef_io.gds"
    cdl.write_text(source_fixture())
    gds.write_bytes(original_gds)
    other = Library(gds_file="unrelated.gds")
    libraries = [Library(spice_file=str(cdl), gds_file=str(gds)) for _ in range(3)] + [other]
    cache = tmp_path / "cache"
    first = io.prepare_io_collateral(libraries, cache)
    assert len(first["files"]) == 2
    for lib in libraries[:-1]:
        assert lib.spice_file == str(cache / "io-collateral/sky130_ef_io.cdl")
        assert lib.gds_file == str(cache / "io-collateral/sky130_ef_io.gds")
    assert other.gds_file == "unrelated.gds"
    assert io.prepare_io_collateral(libraries, cache) == first
    assert cdl.read_text() == source_fixture() and gds.read_bytes() == original_gds
    assert json.loads((cache / "sky130.io-collateral.json").read_text()) == first
    target = cache / "io-collateral/sky130_ef_io.gds"
    target.write_bytes(target.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="Cached IO collateral changed"):
        io.prepare_io_collateral(libraries, cache)


def test_no_io_libraries_need_no_installed_io_files(tmp_path):
    libraries = [Library(gds_file="stdcells.gds")]
    assert io.prepare_io_collateral(libraries, tmp_path)["files"] == []
    assert libraries[0].gds_file == "stdcells.gds"
