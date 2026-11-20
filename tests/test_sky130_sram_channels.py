"""Reserve usable SRAM channels for the configured PG grid, including cached placements."""

from decimal import Decimal
from pathlib import Path
import runpy
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from hammer.logging import HammerVLSILogging
from hammer.par.innovus import Innovus
from hammer.tech.stackup import Metal, Stackup, WidthSpacingTuple


ROOT = Path(__file__).resolve().parents[2]
DRIVER = runpy.run_path(str(ROOT / "hammer-driver"))


def tool_fixture(tmp_path, *, utilization="0.05", width=2, warm=False):
    tool = Innovus()
    tool.run_dir = str(tmp_path)
    tool.top_module = "ChipTop"
    tool.logger = HammerVLSILogging.context("sram-channels-test")
    metal = Metal(name="met2", index=2, direction="vertical", min_width=Decimal("0.14"),
                  max_width=None, pitch=Decimal("0.46"), offset=Decimal("0.23"), grid_unit=Decimal("0.001"),
                  power_strap_widths_and_spacings=[WidthSpacingTuple(width_at_least=0, min_spacing=Decimal("0.32"))],
                  power_strap_width_table=[])
    stackup = Stackup(name="test", grid_unit=Decimal("0.001"), metals=[metal])
    tool.get_stackup = lambda: stackup
    tool.technology = SimpleNamespace(get_placement_site=lambda: SimpleNamespace(x=Decimal("0.46")))
    tool.get_independent_power_nets = lambda: [SimpleNamespace(name="VDD", weight=1)]
    tool.get_independent_ground_nets = lambda: [SimpleNamespace(name="VSS")]
    settings = {"par.power_straps_mode": "generate", "par.generate_power_straps_method": "by_tracks",
                "par.generate_power_straps_options.by_tracks.strap_layers": ["met2"],
                "par.generate_power_straps_options.by_tracks.power_nets": [],
                "technology.core.std_cell_rail_layer": "met1",
                "vlsi.inputs.placement_constraints": ([{"type": "hardmacro", "path": "ChipTop/ram"}] if warm else [])}
    tool.get_setting = settings.__getitem__
    grid = {"track_width": width, "track_spacing": 0, "track_start": 16, "track_offset": 0,
            "blockage_spacing": 4, "pattern": "stripe", "power_utilization": utilization,
            "antenna_trim_shape": "stripe"}
    tool._get_by_tracks_metal_setting = lambda key, layer: grid[key]
    return tool


def test_spacing_uses_grid_period_and_complete_pair_for_every_grid_phase(tmp_path):
    plan = DRIVER["sram_macro_channel_plan"](tool_fixture(tmp_path))
    assert Decimal(plan["width"]) == Decimal("0.60")
    assert Decimal(plan["spacing"]) == Decimal("0.32")
    assert Decimal(plan["pitch"]) == Decimal("36.80")
    assert Decimal(plan["minimum_x"]) == Decimal("57.04")
    assert Decimal(plan["minimum_y"]) == Decimal("41.40")
    window = Decimal(plan["minimum_x"]) - 2 * Decimal(plan["halo"]) - 2 * Decimal(plan["end_guard"])
    pitch, pair = Decimal(plan["pitch"]), Decimal(plan["pair_span"])
    for i in range(800):
        phase = pitch * i / 800
        assert any(0 <= phase + k * pitch and phase + k * pitch + pair <= window for k in [-1, 0, 1])
    old_window = Decimal("41.40") - 2 * Decimal(plan["halo"]) - 2 * Decimal(plan["end_guard"])
    assert not any(0 <= Decimal(24) + k * pitch <= old_window for k in [-1, 0, 1])


@pytest.mark.parametrize("utilization,width,expected", [("0.025", 2, "93.84"), ("0.05", 4, "95.68")])
def test_sizing_tracks_changed_power_grid_settings(tmp_path, utilization, width, expected):
    plan = DRIVER["sram_macro_channel_plan"](tool_fixture(tmp_path, utilization=utilization, width=width))
    assert Decimal(plan["minimum_x"]) == Decimal(expected)


@pytest.mark.parametrize("warm", [False, True])
def test_both_placement_paths_validate_channels_before_fixing_macros(tmp_path, warm):
    tool = tool_fixture(tmp_path, warm=warm)
    commands = []
    tool.append = commands.append
    assert DRIVER["place_sram_macros"](tool)
    text = "\n".join(commands)
    assert "sky130_check_sram_channels $sram_insts" in text
    assert text.index("sky130_check_sram_channels $sram_insts") < text.index("set_db $sram_insts .place_status fixed")
    assert "set sky130_sram_channel_halo 8.28" in text
    assert "-halo_deltas [lrepeat 4 $sky130_sram_channel_halo]" in text
    if warm:
        assert "set_macro_place_constraint" not in text
    else:
        assert "-min_space_to_macro {57.04 41.40}" in text
        assert "-honor_strict_spacing_constraint true" in text
    assert (tmp_path / "sram-pg-channel-plan.json").exists()


def test_tcl_rejects_old_cached_channels_and_allows_wide_or_halo_covered_gaps():
    if shutil.which("tclsh") is None:
        pytest.skip("tclsh unavailable")
    script = f"source {{{ROOT / 'sky130-sram-channels.tcl'}}}\n" + r'''
set geometry [dict create A {0 0 286.88 200} B {328.28 0 615.16 200}]
proc get_db {inst field} {
    global geometry
    if {$field eq ".name"} {return $inst}
    set i [dict get {.bbox.ll.x 0 .bbox.ll.y 1 .bbox.ur.x 2 .bbox.ur.y 3} $field]
    return [lindex [dict get $geometry $inst] $i]
}
if {![catch {sky130_check_sram_channels {A B} 57.04 8.28} message]} {error "Accepted the old 41.4 um channel"}
if {![string match "*without cached SRAM*" $message]} {error "Missing recovery instruction"}
dict set geometry B {343.92 0 630.80 200}
sky130_check_sram_channels {B A} 57.04 8.28
dict set geometry B {294.88 0 581.76 200}
sky130_check_sram_channels {A B} 57.04 8.28
dict set geometry B {328.28 300 615.16 500}
sky130_check_sram_channels {A B} 57.04 8.28
puts CHANNELS_VALIDATED
'''
    result = subprocess.run([shutil.which("tclsh")], input=script, text=True, capture_output=True, check=True)
    assert "CHANNELS_VALIDATED" in result.stdout and result.stderr == ""
