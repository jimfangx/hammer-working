"""IO-plan relative-placement and mainline-hook regressions."""

import csv
from decimal import Decimal
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hammer.technology.sky130.io_plan import COLUMNS, load_plan as raw_load_plan, signal_instance, PlanningContext


ROOT = Path(__file__).resolve().parents[2]


def rows(larger=False):
    suffix = "-larger" if larger else ""
    with (ROOT / f"example-sky130-pin-map{suffix}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_context(larger=False, width=None):
    masters = {r["io_cell"] for r in rows() + rows(True)}
    sizes = {m: (Decimal("75"), Decimal("197.965")) for m in masters}
    sizes.update({"sky130_ef_io__corner_pad": (Decimal("200"), Decimal("204")),
                  "sky130_ef_io__gpiov2_pad_wrapped": (Decimal("80"), Decimal("210.965")),
                  "sky130_fd_io__top_xres4v2": (Decimal("75"), Decimal("200")),
                  "sky130_ef_io__com_bus_slice_20um": (Decimal("20"), Decimal("197.965")),
                  "sky130_ef_io__connect_vcchib_vccd_and_vswitch_vddio_and_vssio_vssa_vssd_slice_20um":
                      (Decimal("20"), Decimal("197.965"))})
    width = Decimal(str(width or (10000 if larger else 3588)))
    return PlanningContext(width, Decimal("25000" if larger else "5188"), width - Decimal("249.78"), sizes)


test_context.__test__ = False


def load_plan(path, **kwargs):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        larger = any(r.get("layout") == "spread" for r in csv.DictReader(stream))
    kwargs.setdefault("context", test_context(larger))
    return raw_load_plan(path, **kwargs)


def fake_pdk(tmp_path):
    folder = tmp_path / "pdk/libs.ref/sky130_fd_io/lef"
    folder.mkdir(parents=True)
    text = "".join(f"MACRO {name}\n SIZE {w} BY {h} ;\nEND {name}\n"
                   for name, (w, h) in test_context().sizes.items())
    (folder / "sky130_fd_io.lef").write_text(text)
    (folder / "sky130_ef_io.lef").write_text("VERSION 5.7 ;\n")
    return tmp_path / "pdk"


def write_plan(tmp_path, data, encoding="utf-8"):
    path = tmp_path / "plan.csv"
    with path.open("w", newline="", encoding=encoding) as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    return path


def test_signal_instance_conventions_and_design_crosscheck():
    assert signal_instance("reset_io") == "iocell_reset/iocell"
    assert signal_instance("bus[0]") == "iocell_bus/iocell"
    assert signal_instance("bus[3]") == "iocell_bus_3/iocell"
    assert signal_instance("nc_9") == "nc_9/iocell"
    plan = load_plan(ROOT / "example-sky130-pin-map.csv")
    collateral = ROOT / "generated-src/chipyard.harness.TestHarness.Sky130RocketConfig/chipyard.harness.TestHarness.Sky130RocketConfig.sky130io.json"
    if collateral.exists():
        plan.validate_design(json.loads(collateral.read_text()))
    design = [{"name": e.instance} for e in plan.entries if e.kind == "pad" and e.data["category"] == "system"]
    plan.validate_design(design)
    with pytest.raises(ValueError, match="Design/CSV instance mismatch"):
        plan.validate_design(design[:-1])


def test_relative_fillers_chain_by_explicit_anchor_not_sheet_order(tmp_path):
    data = rows()
    base = {key: "" for key in COLUMNS}
    a = dict(base, name="guard_a", kind="filler", category="physical", side="N",
             io_cell="sky130_ef_io__com_bus_slice_20um", width_um="20", anchor="N1", placement="after")
    b = dict(a, name="guard_b", anchor="guard_a", spacing_um="5")
    data.extend([b, a])
    plan = load_plan(write_plan(tmp_path, list(reversed(data))))
    offsets = {e.name: e.offset for e in plan.entries}
    assert offsets["guard_a"] == Decimal("461")
    assert offsets["guard_b"] == Decimal("486")
    assert load_plan(write_plan(tmp_path, data)).render() == plan.render()


def test_floorplan_resize_moves_por_and_redistributes_pads(tmp_path):
    path = write_plan(tmp_path, rows(True))
    before = {e.name: e.offset for e in load_plan(path).entries}
    after = {e.name: e.offset for e in load_plan(path, context=test_context(True, 10100)).entries}
    assert after["clock"] > before["clock"]
    assert after["IO_FILLER_POR_TAP"] == Decimal("9776")
    with pytest.raises(ValueError, match="override"):
        load_plan(path, anchors={"core_rihgt": "1"})


def test_intent_sheets_have_no_measurement_columns():
    for path in (ROOT / "example-sky130-pin-map.csv", ROOT / "example-sky130-pin-map-larger.csv",
                 ROOT / "sky130-io-plan-template.csv"):
        with path.open(newline="") as stream:
            assert not any(name.endswith("_um") for name in csv.DictReader(stream).fieldnames)


def test_larger_plan_uses_single_core_rail_clamps():
    core_pads = [row for row in rows(True) if row["category"] == "power_core"]
    assert {row["io_cell"] for row in core_pads} == {
        "sky130_ef_io__vccd_lvc_clamped_pad", "sky130_ef_io__vssd_lvc_clamped_pad"}


def test_larger_plan_separates_clamp_guard_from_connected_por_tap():
    entries = {e.name: e for e in load_plan(ROOT / "example-sky130-pin-map-larger.csv").entries}
    guard, tap = entries["IO_FILLER_MANUAL_S_3"], entries["IO_FILLER_POR_TAP"]
    assert guard.offset + guard.width == entries["VCCD_S13"].offset
    assert guard.data["io_cell"] == "sky130_ef_io__com_bus_slice_20um"
    assert tap.offset == Decimal("9676")
    assert tap.data["io_cell"].startswith("sky130_ef_io__connect_")


def test_spread_uses_lef_widths_and_reserves_filler_groups(tmp_path):
    data = rows(True)
    base = {key: "" for key in COLUMNS}
    data.append(dict(base, name="IO_FILLER_EXTRA", kind="filler", category="physical", side="N",
                     io_cell="wide_guard", anchor="N5", placement="after"))
    context = test_context(True)
    context.sizes["wide_guard"] = (Decimal("40"), Decimal("197.965"))
    plan = load_plan(write_plan(tmp_path, data), context=context)
    pads = sorted((e for e in plan.entries if e.side == "N" and e.kind == "pad"), key=lambda e: e.offset)
    gpio = next(e for e in pads if e.name == "clock_tap")
    filler = next(e for e in plan.entries if e.name == "IO_FILLER_EXTRA")
    assert gpio.width == 80 and filler.width == 40
    assert filler.offset == gpio.offset + 80
    assert pads[5].offset > filler.offset + 40
    assert all(e.offset % context.grid == 0 for e in pads)


def test_spread_rejects_overfull_die(tmp_path):
    context = test_context(True)
    context.sizes["sky130_ef_io__gpiov2_pad_wrapped"] = (Decimal("10000"), Decimal("210"))
    with pytest.raises(ValueError, match="cannot fit"):
        load_plan(write_plan(tmp_path, rows(True)), context=context)


def test_spread_requires_unambiguous_order(tmp_path):
    data = rows(True)
    next(e for e in data if e["slot"] == "N2")["order"] = "1"
    with pytest.raises(ValueError, match="unique positive order"):
        load_plan(write_plan(tmp_path, data))


def test_fixed_caravel_frame_does_not_silently_scale(tmp_path):
    with pytest.raises(ValueError, match="Caravel preset requires"):
        load_plan(write_plan(tmp_path, rows()), context=test_context(width=10000))


def test_dimensions_require_real_context_and_known_cell(tmp_path):
    path = write_plan(tmp_path, rows())
    with pytest.raises(ValueError, match="floorplan/LEF context"):
        raw_load_plan(path)
    context = test_context()
    del context.sizes["sky130_ef_io__gpiov2_pad_wrapped"]
    with pytest.raises(ValueError, match="no LEF SIZE"):
        load_plan(path, context=context)


def test_lef_size_reader_rejects_conflicts(tmp_path):
    from hammer.technology.sky130.io_plan import read_lef_sizes
    first, second = tmp_path / "a.lef", tmp_path / "b.lef"
    first.write_text("MACRO cell\n SIZE 80 BY 210 ;\nEND cell\n")
    second.write_text("MACRO cell\n SIZE 75 BY 210 ;\nEND cell\n")
    assert read_lef_sizes([first])["cell"] == (Decimal("80"), Decimal("210"))
    with pytest.raises(ValueError, match="Conflicting LEF sizes"):
        read_lef_sizes([first, second])


@pytest.mark.parametrize("field,value,message", [
    ("side", "Q", "invalid side"),
    ("slot", "W123", "slot must match"),
    ("width_um", "0", "positive width"),
    ("offset_um", "NaN", "finite"),
    ("offset_um", "-1", "negative"),
    ("direction", "bidirektional", "invalid direction"),
    ("orientation", "R45", "invalid orientation"),
    ("io_cell", "", "explicit master"),
    ("needs_attention", "maybe", "needs_attention"),
    ("assigned_count", "2", "exceeds"),
    ("total_count", "1.5", "integer"),
    ("name", "unsafe};command", "unsupported signal"),
])
def test_invalid_fields_fail_with_row_context(tmp_path, field, value, message):
    data = rows()
    next(d for d in data if d["name"] == "nc_0")[field] = value
    with pytest.raises(ValueError, match=message):
        load_plan(write_plan(tmp_path, data))


@pytest.mark.parametrize("scenario,message", [
    ("cycle", "cyclic"), ("missing", "unknown anchor"), ("cross_side", "same edge"),
    ("both", "exactly one"), ("overlap", "overlapping"), ("duplicate", "duplicate instance"),
    ("no_corner", "exactly one NW"),
])
def test_invalid_relationships_are_rejected(tmp_path, scenario, message):
    data = rows()
    tap = next(d for d in data if d["name"] == "IO_FILLER_RESET_TAP")
    if scenario == "cycle":
        tap["anchor"] = tap["name"]
    elif scenario == "missing":
        tap["anchor"] = "not_a_pad"
    elif scenario == "cross_side":
        tap["anchor"] = "N1"
    elif scenario == "both":
        tap["offset_um"] = "738"
    elif scenario == "overlap":
        tap["placement"] = "align_start"
    elif scenario == "duplicate":
        tap["instance"] = "iocell_reset/iocell"
    else:
        data = [d for d in data if d["side"] != "NW"]
    with pytest.raises(ValueError, match=message):
        load_plan(write_plan(tmp_path, data))


def test_sheet_export_handles_bom_and_quoted_multiline_notes(tmp_path):
    data = rows()
    data[0]["remarks"] = 'Check, with "layout"\nand routing'
    plan = load_plan(write_plan(tmp_path, data, encoding="utf-8-sig"))
    assert plan.entries[0].data["remarks"] == data[0]["remarks"]
    assert plan.render() == load_plan(ROOT / "example-sky130-pin-map.csv").render()
    with pytest.raises(ValueError, match="empty plan"):
        load_plan(ROOT / "sky130-io-plan-template.csv")


def test_cli_roundtrip_resolved_plan_and_no_output_on_validation_failure(tmp_path):
    output, resolved = tmp_path / "chip.io", tmp_path / "resolved.csv"
    pdk = fake_pdk(tmp_path)
    config = {"technology.sky130.sky130A": str(pdk),
              "vlsi.inputs.placement_constraints": [{"path": "ChipTop", "type": "toplevel",
                  "width": 10100, "height": 25000, "margins": {"right": 249.78}}]}
    context = tmp_path / "floorplan.json"
    context.write_text(json.dumps(config))
    command = [sys.executable, str(ROOT / "sky130-io-plan.py"),
               str(ROOT / "example-sky130-pin-map-larger.csv"), "-o", str(output),
               "--resolved", str(resolved), "--floorplan-json", str(context)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert output.read_text() == load_plan(resolved, context=test_context(True, 10100)).render()
    original = output.read_text()
    command += ["--anchor", "core_rihgt=9850.22"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and "override" in result.stderr
    assert output.read_text() == original


def test_driver_uses_selected_csv_for_placement_and_promoted_ports(tmp_path):
    driver = runpy.run_path(str(ROOT / "hammer-driver"))
    hook = next(h for h in driver["Driver"]().get_extra_par_hooks()
                if h.step is not None and h.step.name == "efabless_ring_io")
    assert hook.target_name == "floorplan_design"
    assert hook.location.name == "InsertPostStep"
    data = rows(True)
    clock = next(d for d in data if d["name"] == "clock_tap")
    clock.update(name="review_output", instance="iocell_review_output/iocell")
    path = write_plan(tmp_path, data)
    settings = {"technology.sky130.use_io_cells": True,
                "technology.sky130.sky130A": str(fake_pdk(tmp_path)),
                "technology.sky130.io_plan_csv": str(path),
                "vlsi.inputs.placement_constraints": [{"path": "ChipTop", "type": "toplevel",
                    "width": 10100, "height": 25000, "margins": {"right": 249.78}}]}
    commands = []
    def append(command):
        if command.startswith("read_io_file "):
            assert (tmp_path / "sky130-io-plan.io").is_file()
        commands.append(command)
    tool = SimpleNamespace(get_setting=settings.__getitem__, run_dir=str(tmp_path), top_module="ChipTop",
        logger=SimpleNamespace(info=lambda _: None), append=append,
        get_independent_power_nets=lambda: [SimpleNamespace(name="VDD")],
        get_independent_ground_nets=lambda: [SimpleNamespace(name="VSS")])
    assert not (tmp_path / "par-input.json").exists()
    driver["efabless_ring_io"](tool)
    output = (tmp_path / "sky130-io-plan.io").read_text()
    assert 'name = "IO_FILLER_POR_TAP"' in output and 'offset = 9776' in output
    assert not (tmp_path / "sky130-io-plan.d").exists()
    driver["assign_chiptop_io_pins"](tool)
    assert "review_output" in commands[-1] and "clock_tap" not in commands[-1]
    assert "nc_27" not in commands[-1]
    assert "VDDIO VDD VDDA VSS" in commands[-1]
    del settings["technology.sky130.io_plan_csv"]
    settings["technology.sky130.io_file"] = str(ROOT / "chip-sky130-larger.io")
    assert sum(e.kind == "pad" for e in driver["chiptop_io_plan"](tool).entries) == 166
