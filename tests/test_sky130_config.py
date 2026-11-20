"""Sky130 technology configuration regressions independent of installed PDKs."""

import pytest

from hammer.technology.sky130 import SKY130Tech
from hammer.utils import LEFUtils


@pytest.mark.parametrize("uncompressed", [False, True])
def test_scl_corners_exclude_backups_and_derived_variants(tmp_path, monkeypatch, uncompressed):
    scl = tmp_path / "scl"
    lib_dir = scl / "sky130_scl_9T" / "lib"
    lib_dir.mkdir(parents=True)
    expected = []
    for corner in ("ff_1.98_0", "ss_1.62_125", "tt_1.8_25"):
        canonical = f"sky130_{corner}_nldm.lib"
        names = [canonical + ".gz", canonical + "~", canonical + ".gz.orig",
                 f"sky130_{corner}_nldm_dontFalse.lib.gz"]
        if uncompressed:
            names.append(canonical)
        for name in names:
            (lib_dir / name).touch()
        expected.append(str(lib_dir / (canonical if uncompressed else canonical + ".gz")))

    settings = {
        "technology.sky130.stdcell_library": "sky130_scl",
        "technology.sky130.sky130A": str(tmp_path / "open-pdks"),
        "technology.sky130.sky130_cds": str(tmp_path / "cds"),
        "technology.sky130.sky130_scl": str(scl),
        "technology.sky130.sram22_sky130_macros": str(tmp_path / "sram22"),
        "technology.sky130.drc_deck": str(tmp_path / "drc.pvl"),
    }
    # Metal geometry is unrelated to corner discovery.
    monkeypatch.setattr(LEFUtils, "get_metals", lambda _: [])
    tech = SKY130Tech()
    tech.get_setting = settings.__getitem__
    tech.gen_config()

    libraries = [lib for lib in tech.config.libraries if lib.nldm_liberty_file]
    assert [lib.nldm_liberty_file for lib in libraries] == expected
    assert [lib.corner.nmos for lib in libraries] == ["fast", "slow", "typical"]
    assert [lib.supplies.VDD for lib in libraries] == ["1.95 V", "1.60 V", "1.80 V"]
