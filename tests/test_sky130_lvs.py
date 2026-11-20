"""Regressions for mixed Cadence/openPDKs Sky130 verification inputs."""

from pathlib import Path
import json
import runpy
import shutil
import subprocess

import pytest

from hammer.lvs.pegasus import PegasusLVS
from hammer.par.innovus import Innovus
from hammer.vlsi import HierarchicalMode
from hammer.tech import TechJSON, LVSDeck
from hammer.logging import HammerVLSILogging
from hammer.technology.sky130 import (
    SKY130Tech,
    pegasus_lvs_add_130a_primitives,
    pegasus_lvs_blackbox_srams,
    pegasus_lvs_prepare_schematic,
    sky130_innovus_settings,
)
from hammer.technology.sky130.lvs_netlists import (
    IO_HIERARCHY_EXPANSIONS, SCHEMATIC_PATH, patch_pegasus_generic_poly,
    patch_pegasus_pw_diode, spice_subcircuits,
)
from hammer.technology.sky130.lvs_translate import translate_libraries


def make_tool(tmp_path, settings):
    tool = PegasusLVS()
    tool.run_dir = str(tmp_path)
    tool.get_setting = settings.__getitem__
    return tool


def test_top_level_runner_passes_overlay_to_existing_make_target(tmp_path):
    import hashlib
    import shlex
    root = Path(__file__).resolve().parents[2]
    helper = runpy.run_path(str(root / "sky130-lvs-normal-flow.py"))
    project, output = tmp_path / "project", tmp_path / "integration"
    project.mkdir(); output.mkdir()
    snapshot = project / "lvs-input.json"
    snapshot.write_text('{"old_config": true}\n')
    layout, netlist = tmp_path / "chip.gds", tmp_path / "chip.v"
    layout.write_text("qualified layout"); netlist.write_text("qualified netlist")
    record = {kind: str(path) for kind, path in (("layout", layout), ("netlist", netlist))}
    record.update({kind + "_sha256": hashlib.sha256(Path(record[kind]).read_bytes()).hexdigest()
                   for kind in ("layout", "netlist")})
    (output / "equivalence.json").write_text(json.dumps(record))
    overlay = {"technology.sky130.lvs_mixed_library_compatibility": True,
               "lvs.inputs.layout_file": str(layout), "lvs.inputs.schematic_files": [str(netlist)]}
    (output / "inputs.json").write_text(json.dumps(overlay))
    helper["write_top_level_runner"](project, output)
    command = next(line for line in (output / "run-top-level.sh").read_text().splitlines()
                   if line.startswith("make "))
    arguments = shlex.split(command)
    assert arguments[:4] == ["make", "-f", str(project / "hammer.d"), "redo-lvs"]
    assert "HAMMER_EXTRA_ARGS=" + shlex.join(["-p", str(output / "inputs.json")]) in arguments
    saved = json.loads((output / "top-level/equivalence.json").read_text())
    assert saved["normal_run_directory"] == str(project / "lvs-rundir")
    assert snapshot.read_text() == '{"old_config": true}\n'
    overlay["technology.sky130.lvs_mixed_library_compatibility"] = False
    (output / "inputs.json").write_text(json.dumps(overlay))
    with pytest.raises(ValueError, match="overlay differs"):
        helper["write_top_level_runner"](project, output)


def test_mixed_library_profile_hook_is_explicit_idempotent_and_preserves_strict_controls(tmp_path, monkeypatch):
    from hammer.technology.sky130.lvs_compat import PADISO_CELLS, compatibility_enabled
    assert not compatibility_enabled(make_tool(tmp_path, {}))
    with pytest.raises(TypeError, match="must be boolean"):
        compatibility_enabled(make_tool(tmp_path, {"technology.sky130.lvs_mixed_library_compatibility": "yes"}))
    cells = tmp_path / "cells.spice"
    cells.write_text("".join(
        f".subckt {name} P_CORE PADISOL PADISOR\n"
        "RIL P_CORE PADISOL res_generic_m3 w=1.1825e-5 l=1e-8\n"
        "RIR P_CORE PADISOR res_generic_m3 w=1.1825e-5 l=1e-8\n.ends\n"
        for name in sorted(PADISO_CELLS)) +
        ".subckt sky130_fd_io__short_fixture a b\n* RI1 a b short\n"
        "RI1 a b res_generic_m1 w=1e-6 l=1e-8\n.ends\n"
        ".subckt sky130_ef_io__vccd_lvc_clamped_pad P A B\n"
        "Xpad P A B sky130_fd_io__top_power_lvc_wpad\n.ends\n")
    settings = {"technology.sky130.lvs_mixed_library_compatibility": True,
                "technology.sky130.lvs_blackbox_srams": False}
    tool = make_tool(tmp_path, settings)
    tool.top_module = "ChipTop"
    tool.get_physical_only_cells = lambda: ["FILL_DECAP8", "FILL_DECAP16"]
    tool.logger = HammerVLSILogging.context("mixed-profile-test")
    monkeypatch.setattr("hammer.technology.sky130.pegasus_lvs_add_130a_primitives", lambda _: True)
    control = Path(tool.lvs_ctl_file)
    control.write_text(f'schematic_path "{cells}" spice;\nschematic_path "chip.v" verilog;\n')
    pegasus_lvs_prepare_schematic(tool)
    first = control.read_text()
    pegasus_lvs_prepare_schematic(tool)
    assert control.read_text() == first
    output = tmp_path / "sky130.pegasus.lvs.cdl"
    assert "res_io_short_m1" in output.read_text() and "res_io_padiso_m3" in output.read_text()
    manifest = json.loads(output.with_suffix(".json").read_text())
    assert manifest["mixed_library_compatibility"]["ordinary_mos_poly_and_real_m1_m4_tolerance_percent"] == 0
    assert "lvs_filter_device FILL_DECAP8 -open -layout;" in first
    assert "virtual_connect" not in first and "lvs_join_nets" not in first
    assert "sky130_ef_io__vccd_lvc_clamped_pad" in manifest["hierarchy_expansions"]
    assert manifest["padiso_wrapper_expansions"] == ["sky130_ef_io__vccd_lvc_clamped_pad"]
    assert manifest["padiso_wrapper_roots"] == {
        "sky130_ef_io__vccd_lvc_clamped_pad": ["sky130_fd_io__top_power_lvc_wpad"]}
    assert cells.read_text().count("res_io_short_m1") == 0
    stale = json.loads(json.dumps(manifest))
    stale["mixed_library_compatibility"]["version"] = 1
    output.with_suffix(".json").write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="Regenerate the Hammer LVS control"):
        pegasus_lvs_prepare_schematic(tool)
    output.with_suffix(".json").write_text(json.dumps(manifest))
    output.write_text(output.read_text() + "* altered\n")
    with pytest.raises(ValueError, match="Generated mixed-library CDL changed"):
        pegasus_lvs_prepare_schematic(tool)


def test_mixed_profile_refuses_unvalidated_por_source_and_nonphysical_decap_filter(tmp_path):
    from hammer.technology.sky130.lvs_compat import prepare_source_overlays, prepare_compatibility_sources
    source = tmp_path / "simple_por.spice"
    source.write_text(".subckt BC_sky130_fd_sc_hvl__schmittbuf_1 a b\n.ends\n")
    with pytest.raises(ValueError, match="source revision changed"):
        prepare_source_overlays([source], tmp_path / "run")
    with pytest.raises(ValueError, match="physical-only decap exclusions"):
        prepare_compatibility_sources(source, {}, "ChipTop", [])


@pytest.mark.parametrize("pads", [[], ["top_power_lvc_wpad"],
                                  ["top_power_lvc_wpad", "top_ground_lvc_wpad"]])
def test_compatibility_accepts_core_only_and_partial_io_imports(tmp_path, pads):
    from hammer.technology.sky130.lvs_compat import prepare_compatibility_sources
    source = ".subckt core d g s b\nM0 d g s b nfet_01v8 L=0.15e-6 W=1e-6\n.ends\n"
    for name in pads:
        source += (f".subckt sky130_fd_io__{name} P_CORE PADISOL PADISOR\n"
                   "RIL P_CORE PADISOL res_generic_m3 w=1.1825e-5 l=1e-8\n"
                   "RIR P_CORE PADISOR res_generic_m3 w=1.1825e-5 l=1e-8\n.ends\n")
    output = tmp_path / "source.cdl"
    output.write_text(source)
    manifest = {"sources": [], "deck_limitations": [],
                "cell_sources": {b.name: "fixture" for b in spice_subcircuits(source)}}
    prepare_compatibility_sources(output, manifest, "core", ["FILL_DECAP8", "FILL_DECAP16"])
    assert manifest["imported_padiso_cells"] == sorted("sky130_fd_io__" + p for p in pads)
    assert manifest["annotated_io_short_model_changes"] == {}
    assert source.split(".ends\n", 1)[0] in output.read_text()
    if not pads:
        assert output.read_text() == source
        assert manifest["hierarchy_expansions"] == []
    else:
        # Reduced imports still reject a malformed PADISO definition.
        output.write_text(source.replace("RIR P_CORE PADISOR", "RIR P_CORE PADISOL"))
        with pytest.raises(ValueError, match="Unexpected ring terminal"):
            prepare_compatibility_sources(output, manifest, "core", ["FILL_DECAP8", "FILL_DECAP16"])


def test_no_io_lvs_hook_retains_mixed_library_profile_without_io_definitions(tmp_path, monkeypatch):
    source = tmp_path / "core.cdl"
    source.write_text(".subckt core d g s b\nM0 d g s b nfet_01v8 L=0.15e-6 W=1e-6\n.ends\n")
    tool = make_tool(tmp_path, {"technology.sky130.use_io_cells": False,
                               "technology.sky130.lvs_mixed_library_compatibility": True,
                               "technology.sky130.lvs_blackbox_srams": False})
    tool.top_module = "core"
    tool.get_physical_only_cells = lambda: ["FILL_DECAP8", "FILL_DECAP16"]
    tool.logger = HammerVLSILogging.context("no-io-profile-test")
    monkeypatch.setattr("hammer.technology.sky130.pegasus_lvs_add_130a_primitives", lambda _: True)
    Path(tool.lvs_ctl_file).write_text(f'schematic_path "{source}" cdl;\n')
    assert pegasus_lvs_prepare_schematic(tool)
    manifest = json.loads((tmp_path / "sky130.pegasus.lvs.json").read_text())
    assert manifest["mixed_library_compatibility"]["ordinary_mos_poly_and_real_m1_m4_tolerance_percent"] == 0
    assert manifest["imported_padiso_cells"] == []
    assert manifest["padiso_wrapper_expansions"] == []
    assert manifest["hierarchy_expansions"] == []
    assert "nfet_01v8" in (tmp_path / "sky130.pegasus.lvs.cdl").read_text()


def test_io_short_classification_preserves_real_resistors_and_rejects_wrong_terminals():
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-io-lvs.py"))
    source = (".SUBCKT sky130_fd_io__example A B\n"
              "* RI1 A mid short\n"
              "RI1 A mid res_generic_m1 W=6.6e-7 L=1e-8\n"
              "Rreal mid B res_generic_m1 W=1e-6 L=4e-6\n"
              "* RM5 A B short\n"
              "RM5 A B res_generic_m5 W=1e-6 L=4e-6\n.ENDS\n")
    result, changes = helper["classify_source_shorts"](source)
    assert result == source.replace("RI1 A mid res_generic_m1", "RI1 A mid res_io_short_m1")
    assert changes == {"sky130_fd_io__example": {"RI1": "res_io_short_m1"}}
    assert helper["classify_source_shorts"](result) == (result, {})
    with pytest.raises(ValueError, match="terminals differ"):
        helper["classify_source_shorts"](source.replace("* RI1 A mid short", "* RI1 A B short"))
    with pytest.raises(ValueError, match="outside IO"):
        helper["classify_source_shorts"](source.replace("sky130_fd_io__example", "standard_cell"))


def test_padiso_ring_candidate_is_scoped_and_preserves_source_dimensions():
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-m3-ring-lvs.py"))
    source = (".SUBCKT sky130_fd_io__top_power_lvc_wpad P_CORE PADISOL PADISOR\n"
              "RIL P_CORE PADISOL res_generic_m3 w=1.1825e-05 l=1e-08\n"
              "RIR P_CORE PADISOR res_generic_m3 w=1.1825e-05 l=1e-08\n"
              "Rreal P_CORE other res_generic_m3 w=1e-6 l=4e-6\n.ENDS\n"
              ".SUBCKT unrelated A B\nRIL A B res_generic_m3 w=1e-6 l=4e-6\n.ENDS\n")
    result, changes = helper["classify_padiso_rings"](source)
    assert result == source.replace("PADISOL res_generic_m3", "PADISOL res_io_padiso_m3").replace(
        "PADISOR res_generic_m3", "PADISOR res_io_padiso_m3")
    assert changes == {"sky130_fd_io__top_power_lvc_wpad": ["RIL", "RIR"]}
    with pytest.raises(ValueError, match="Unexpected ring terminal"):
        helper["classify_padiso_rings"](source.replace("RIL P_CORE PADISOL", "RIL P_CORE PADISOR"))
    with pytest.raises(ValueError, match="two qualified PADISO"):
        helper["classify_padiso_rings"](source.replace("RIR P_CORE PADISOR", "other P_CORE PADISOR"))
    with pytest.raises(ValueError, match="one probed M3"):
        helper["partition_ring_deck"]("unrecognized deck")


def test_padiso_width_policy_changes_only_the_explicit_equivalent_model_check():
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-m3-ring-lvs.py"))
    original = ("device R (res_generic_m3) met3_res met3 (P) met3 (N) "
                "cmacro RES_PROPERTIES met3_res met3\n"
                "lvs_check_property R (res_generic_m3) W W -tolerance 0;\n")
    strict = helper["partition_ring_deck"](original)
    bounded = helper["partition_ring_deck"](original, width_tolerance=5)
    assert bounded == strict.replace(
        "lvs_check_property R (res_io_padiso_m3) W w -tolerance 0;",
        "lvs_check_property R (res_io_padiso_m3) W w -tolerance 5;")
    assert "lvs_check_property R (res_io_padiso_m3) L l -tolerance 0;" in bounded
    assert "lvs_check_property R (res_generic_m3) W W -tolerance 0;" in bounded
    with pytest.raises(ValueError, match="PADISO width policy"):
        helper["partition_ring_deck"](original, width_tolerance=10)


def test_padiso_wrappers_are_discovered_transitively_without_expanding_other_cells():
    from hammer.technology.sky130.lvs_compat import padiso_wrapper_expansions
    source = (
        ".subckt sky130_fd_io__top_power_lvc_wpad a b\nR0 a b res_io_padiso_m3 w=1 l=1\n.ends\n"
        ".subckt sky130_ef_io__new_clamp_variant a b\n"
        "Xpad a b\n+ sky130_fd_io__top_power_lvc_wpad m=1\n.ends\n"
        ".subckt sky130_ef_io__outer a b\nXpad a b sky130_ef_io__new_clamp_variant\n.ends\n"
        ".subckt unrelated a b\nXpad a b sky130_ef_io__outer\n.ends\n"
        ".subckt sky130_ef_io__unrelated a b\nXpad a b other_cell\n.ends\n")
    assert padiso_wrapper_expansions(source) == ["sky130_ef_io__new_clamp_variant", "sky130_ef_io__outer"]
    assert "res_io_padiso_m3" in source  # Discovery does not rewrite circuitry.
    with pytest.raises(ValueError, match="Recursive IO wrapper"):
        padiso_wrapper_expansions(".subckt sky130_ef_io__loop a\nX0 a sky130_ef_io__loop\n.ends\n")
    with pytest.raises(ValueError, match="Unqualified IO clamp topology"):
        padiso_wrapper_expansions(".subckt sky130_ef_io__future_clamped4_pad a\nX0 a unknown_pad\n.ends\n")


@pytest.mark.parametrize("clamp,root", [
    ("vddio_hvc_clamped_pad", "top_power_hvc_wpadv2"),
    ("vssio_hvc_clamped_pad", "top_ground_hvc_wpad"),
    ("vdda_hvc_clamped_pad", "top_power_hvc_wpadv2"),
    ("vssa_hvc_clamped_pad", "top_ground_hvc_wpad"),
    ("vccd_lvc_clamped_pad", "top_power_lvc_wpad"),
    ("vssd_lvc_clamped_pad", "top_ground_lvc_wpad"),
    ("vccd_lvc_clamped2_pad", "top_power_lvc_wpad"),
    ("vssd_lvc_clamped2_pad", "top_ground_lvc_wpad"),
    ("vccd_lvc_clamped3_pad", "top_power_lvc_wpad"),
    ("vssd_lvc_clamped3_pad", "top_ground_lvc_wpad"),
    ("vddio_lvc_clamped_pad", "top_power_lvc_wpad"),
    ("vssio_lvc_clamped_pad", "top_ground_lvc_wpad"),
])
def test_each_available_clamp_works_without_other_padframe_variants(tmp_path, clamp, root):
    from hammer.technology.sky130.lvs_compat import (
        PADISO_CELLS, compatibility_control, io_clamp_cells, prepare_compatibility_sources,
    )
    name, master = "sky130_ef_io__" + clamp, "sky130_fd_io__" + root
    source = "".join(
        f".subckt {cell} P_CORE PADISOL PADISOR\n"
        "RIL P_CORE PADISOL res_generic_m3 w=1.1825e-5 l=1e-8\n"
        "RIR P_CORE PADISOR res_generic_m3 w=1.1825e-5 l=1e-8\n.ends\n"
        for cell in sorted(PADISO_CELLS))
    source += (f".subckt {name} p l r\nXpad p l r {master}\n.ends\n"
               ".subckt sky130_fd_io__short_fixture a b\n* RI1 a b short\n"
               "RI1 a b res_generic_m1 w=1e-6 l=1e-8\n.ends\n")
    output = tmp_path / "source.cdl"
    output.write_text(source)
    manifest = {"sources": [], "deck_limitations": [],
                "cell_sources": {b.name: "fixture" for b in spice_subcircuits(source)}}
    expanded = prepare_compatibility_sources(output, manifest, "ChipTop", ["FILL_DECAP8", "FILL_DECAP16"])
    assert io_clamp_cells(source) == [name]
    assert name in expanded
    assert manifest["padiso_wrapper_roots"] == {name: [master]}
    control = compatibility_control(expanded)
    assert "virtual_connect" not in control and "lvs_join_nets" not in control
    assert f"Xpad p l r {master}" in output.read_text()
    # The same clamp remains a comparison root when checked by itself.
    output.write_text(source)
    assert name not in prepare_compatibility_sources(
        output, manifest, name, ["FILL_DECAP8", "FILL_DECAP16"])


def test_clamp_qualification_preserves_source_circuits_and_chip_inputs(tmp_path):
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-clamp-lvs.py"))
    leaf = ".subckt pad a b\nR0 a b res_io_padiso_m3 w=1.1825e-5 l=1e-8\n.ends\n"
    root = ".subckt clamp a b\nX0 a b pad\n.ends\n"
    unused = ".subckt unrelated a b\nR0 a b res_generic_m3 w=1 l=2\n.ends\n"
    reduced = helper["reachable_source"](leaf + root + unused, ["clamp"])
    assert leaf in reduced and root in reduced and unused not in reduced
    with pytest.raises(ValueError, match="Unresolved"):
        helper["reachable_source"](root, ["clamp"])
    with pytest.raises(ValueError, match="global statements"):
        helper["reachable_source"](".param width=1\n" + leaf + root, ["clamp"])
    control = ('schematic_path "/old/chip.cdl" cdl;\n'
               'schematic_path "/old/chip.v" verilog -detect_buses;\n'
               'schematic_primary ChipTop;\nlayout_primary ChipTop;\n'
               'layout_path "/old/chip.gds";\nlvs_power_name VDD;\nlvs_ground_name VSS;\n'
               'lvs_report_file "/old/ChipTop.lvs_results";\n'
               'results_db -erc "/old/ChipTop.erc_errors" -ascii;\n'
               'report_summary -erc "/old/ChipTop.erc_results" -replace;\n'
               'lvs_exclude_hcell old_helper;\nlvs_write_netlist -layout "/old/dump.cdl";\n')
    candidate = helper["case_control"](control, tmp_path, {"old_helper", "clamp"})
    for line in control.splitlines()[:7]:
        assert line in candidate
    assert '"/old/ChipTop.' not in candidate and '"/old/dump.cdl"' not in candidate
    assert "lvs_exclude_hcell clamp old_helper;" in candidate
    assert "virtual_connect" not in candidate and "lvs_join_nets" not in candidate
    isolated = helper["case_control"](control, tmp_path, {"clamp", "pad"}, primary="clamp",
                                        layout=tmp_path / "subset.gds", source=tmp_path / "subset.cdl")
    assert "verilog" not in isolated and "lvs_power_name" not in isolated
    assert "lvs_exclude_hcell pad;" in isolated and "schematic_primary clamp;" in isolated
    assert '"/old/chip.' not in isolated
    with pytest.raises(ValueError, match="Unexpected virtual connection"):
        helper["case_control"](control + "virtual_connect -depth all;\n", tmp_path, set())


def test_sram_namespace_audit_distinguishes_sizing_without_changing_macro_circuits():
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-sram-lvs.py"))
    def leaf(name, width):
        return (f".SUBCKT {name} d g s b\n"
                f"X0 d g s b sky130_fd_pr__nfet_01v8 l=0.15 w={width}\n.ENDS\n")
    def macro(name, child):
        return f".SUBCKT {name} d g s b\nX1 d g s b {child}\n.ENDS\n"
    fingerprint = helper["circuit_fingerprints"]
    aggregate = fingerprint(leaf("helper", 1) + leaf("helper_1", 2)
                            + macro("macro_a", "helper") + macro("macro_b", "helper_1"))
    individuals = {"macro_a": fingerprint(leaf("helper", 1) + macro("macro_a", "helper")),
                   "macro_b": fingerprint(leaf("helper", 2) + macro("macro_b", "helper"))}
    audit = helper["namespace_audit"](aggregate, individuals)
    assert audit["excluded_internal_hcells"] == ["helper", "helper_1"]
    assert audit["ambiguous_internal_names"] == {
        "helper": {"macro_a": ["helper"], "macro_b": ["helper_1"]}}
    assert audit["macro_circuits_match_individual_sources"] == ["macro_a", "macro_b"]
    wrong = dict(individuals)
    wrong["macro_b"] = fingerprint(leaf("helper", 3) + macro("macro_b", "helper"))
    with pytest.raises(ValueError, match="Aggregate differs"):
        helper["namespace_audit"](aggregate, wrong)
    with pytest.raises(ValueError, match="Recursive SRAM"):
        fingerprint(".SUBCKT loop a\nX1 a loop\n.ENDS\n")


def test_sram_namespace_discovers_selected_macros_and_single_macro_aliases(tmp_path):
    from hammer.technology.sky130.lvs_compat import audit_sram_namespace
    def leaf(name, width):
        return f".subckt {name} d g s b\nX0 d g s b sky130_fd_pr__nfet_01v8 w={width} l=0.15\n.ends\n"
    def macro(name, child):
        return f".subckt {name} d g s b\nX1 d g s b {child}\n.ends\n"
    names = ["sram22_128x32m4w8", "sram22_512x128m4w8", "sram22_256x16m8w8"]
    bundle = tmp_path / "sram22.spice"
    bundle.write_text(leaf("driver", 1) + leaf("driver_9", 2) +
                      macro(names[0], "driver") + macro(names[1], "driver_9") +
                      macro(names[2], "driver"))
    for name, width in zip(names, [1, 2, 1]):
        folder = tmp_path / name
        folder.mkdir()
        (folder / (name + ".spice")).write_text(leaf("driver", width) + macro(name, "driver"))
    netlist = tmp_path / "chip.v"
    netlist.write_text(f"// {names[2]} is unused\n/* {names[0]}\n unused */\n"
                       f"{names[1]} \\cache/mem ( .d(d) );\n")
    audit = audit_sram_namespace(bundle, "ChipTop", [netlist])
    assert audit["macro_circuits_match_individual_sources"] == [names[1]]
    assert audit["excluded_internal_hcells"] == ["driver", "driver_9"]
    assert audit["selection"] == "schematic"
    assert audit["individual_sources"][0]["sha256"]
    assert audit_sram_namespace(bundle, names[1])["excluded_internal_hcells"] == ["driver", "driver_9"]
    assert audit_sram_namespace(bundle, "ChipTop")["macro_circuits_match_individual_sources"] == sorted(names)
    netlist.write_text("module ChipTop; endmodule\n")
    assert audit_sram_namespace(bundle, "ChipTop", [netlist])["macro_circuits_match_individual_sources"] == []
    netlist.write_text(f"{names[1]} mem ( .d(d) );\n")
    (tmp_path / names[1] / (names[1] + ".spice")).write_text(leaf("driver", 3) + macro(names[1], "driver"))
    with pytest.raises(ValueError, match="Aggregate differs"):
        audit_sram_namespace(bundle, "ChipTop", [netlist])


def test_sram_edge_sizing_keeps_models_pins_and_strict_comparison_rules():
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-sram-lvs.py"))
    n_pins = "nfet (G) nSourceDrain (S) nSourceDrain (D) pwell_all (B)"
    p_pins = "hvtpfet (G) pSourceDrain (S) pSourceDrain (D) nwell (B)"
    untouched = ("device MP (pfet_01v8) pfet_01v8_rec pfet (G) pSourceDrain (S) "
                 "pSourceDrain (D) nwell (B)\n"
                 "lvs_check_property MN (nfet_01v8) L l -tolerance 0;\n"
                 "lvs_check_property MN (nfet_01v8) W w -tolerance 0;\n"
                 "lvs_check_property MP (pfet_01v8_hvt) L l -tolerance 0;\n"
                 "lvs_check_property MP (pfet_01v8_hvt) W w -tolerance 0;\n")
    deck = (f"device MN (nfet_01v8) nfet_01v8_rec {n_pins}\n"
            f"device MP (pfet_01v8_hvt) hvtpfet_01v8_rec {p_pins}\n" + untouched)
    candidate = helper["edge_device_candidate"](deck)
    assert untouched in candidate
    assert f"device MN (nfet_01v8) SRAM_EDGE_N_ORDINARY {n_pins}\n" in candidate
    assert f"device MP (pfet_01v8_hvt) SRAM_EDGE_P_ORDINARY {p_pins}\n" in candidate
    assert f"device MN (nfet_01v8) SRAM_EDGE_N_GATES {n_pins} cmacro" in candidate
    assert f"device MP (pfet_01v8_hvt) SRAM_EDGE_P_GATES {p_pins} cmacro" in candidate
    assert "lvs_filter" not in candidate and "lvs_black_box" not in candidate
    with pytest.raises(ValueError, match="already applied"):
        helper["edge_device_candidate"](candidate)
    with pytest.raises(ValueError, match="Expected one unmodified"):
        helper["edge_device_candidate"](deck.replace("nfet_01v8_rec", "unknown_gate"))
    with pytest.raises(ValueError, match="Expected one unmodified"):
        helper["edge_device_candidate"](deck + deck)


def test_por_second_mim_candidate_keeps_first_mim_and_other_comparison_rules():
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-por-lvs.py"))
    first_mim = ('device C (cap_mim_m3__base) capacitor top_plate (PLUS) bottom_plate (MINUS) '
                 '< cap_width > < cap_length > -element "C" cmacro CAP_PROPERTIES capacitor cap_width cap_length')
    unchanged = ('connect met5 met4 -by via4\n'
                 'lvs_check_property C L L\nlvs_check_property C W W\n'
                 'lvs_check_property MN (nfet_01v8) W w -tolerance 0;\n')
    deck = ('layer_def via4 1037\nlayer_map 71 -datatype 44 1037\n'
            'not via3_in capm -outputlayer via3\n'
            'select -cut -not capm via3_in -outputlayer dummy_capacitor\n'
            'connect met4 top_plate\n' + first_mim + '\n' + unchanged)
    result = helper["mim2_candidate"](deck)
    assert first_mim in result and unchanged in result
    assert 'layer_def via4_in 1037\nlayer_map 71 -datatype 44 1037\n' in result
    assert 'not via4_in cap2m -outputlayer via4' in result
    assert 'device C (cap_mim_m3_2)' in result
    assert 'connect met4 POR_MIM2_BOTTOM' in result
    assert 'copy cap2m -outputlayer POR_MIM2_TOP' in result
    assert 'and cap2m via4_in -outputlayer POR_MIM2_CONTACT' in result
    assert 'connect met5 POR_MIM2_TOP -by POR_MIM2_CONTACT' in result
    assert 'and cap2m met5 -outputlayer POR_MIM2_TOP' not in result
    assert 'lvs_filter' not in result and 'lvs_black_box' not in result
    with pytest.raises(ValueError, match="already applied"):
        helper["mim2_candidate"](result)
    with pytest.raises(ValueError, match="via4 input layer"):
        helper["mim2_candidate"](deck.replace('layer_def via4 1037', 'layer_def other 1037'))
    with pytest.raises(ValueError, match="MIM anchor"):
        helper["mim2_candidate"](deck.replace(first_mim, ''))


def test_diffusion_resistor_terminals_use_gate_cut_source_drain_without_other_edits():
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-por-lvs.py"))
    original = ('not ndiff_all diff_res -outputlayer ndiff\n'
                'select -touch ndiff diff_res -outputlayer np_term\n'
                'not pdiff_all diff_res -outputlayer pdiff\n'
                'select -touch pdiff diff_res -outputlayer pp_term\n'
                'connect li1 np_term -by licon1\nconnect li1 pp_term -by licon1\n'
                'device R (RES_GENERIC_ND) diff_res np_term (P) np_term (N)\n'
                'lvs_check_property R (RES_GENERIC_ND) L L -tolerance 0;\n')
    expected = original.replace('touch ndiff diff_res', 'touch nSourceDrain diff_res').replace(
        'touch pdiff diff_res', 'touch pSourceDrain diff_res')
    result = helper["diffusion_terminal_candidate"](original)
    assert result == expected
    with pytest.raises(ValueError, match="np_term derivation"):
        helper["diffusion_terminal_candidate"](result)
    with pytest.raises(ValueError, match="pp_term derivation"):
        helper["diffusion_terminal_candidate"](original.replace('touch pdiff', 'touch unknown'))


def test_por_precision_correction_changes_only_the_original_schmitt_resistor_length():
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-por-closeout.py"))
    line = "X4 a_78_463# VGND VNB sky130_fd_pr__res_generic_nd__hv w=0.29 l=1.36"
    other = ".subckt unrelated a b c\n" + line + "\n.ends\n"
    original = other + ".subckt BC_sky130_fd_sc_hvl__schmittbuf_1 X A VPWR VGND VNB VPB\n" + line + "\n.ends\n"
    result = helper["correct_por_source"](original)
    assert result == original[:len(other)] + original[len(other):].replace("l=1.36", "l=1.355")
    with pytest.raises(ValueError, match="original PoR X4"):
        helper["correct_por_source"](result)
    for wrong in ("w=0.30", "l=1.35", "X5", "a_different_node"):
        source = original.replace(line, line.replace(
            "w=0.29" if wrong.startswith("w=") else "l=1.36" if wrong.startswith("l=")
            else "X4" if wrong == "X5" else "a_78_463#", wrong))
        with pytest.raises(ValueError, match="original PoR X4"):
            helper["correct_por_source"](source)
    with pytest.raises(ValueError, match="one custom PoR"):
        helper["correct_por_source"](original + original)


@pytest.mark.parametrize("filler_master", [
    "sky130_ef_io__com_bus_slice_20um",
    "sky130_ef_io__connect_vcchib_vccd_and_vswitch_vddio_and_vssio_vssa_vssd_slice_20um",
])
@pytest.mark.parametrize("mode", ["new", "existing", "wrong_orientation", "wrong_net", "wrong_master"])
def test_por_vddio_via_geometry_guards_and_idempotence(mode, filler_master):
    executable = shutil.which("tclsh")
    if executable is None:
        pytest.skip("tclsh unavailable")
    hook = Path(__file__).resolve().parents[2] / "sky130-por-vddio.tcl"
    stub = r'''
set created 0
proc get_db {object args} {
    global mode filler_master
    set attr [lindex $args 0]
    if {$object eq "insts"} {
        if {$attr eq "por"} { return porObj }
        if {$attr eq "IO_FILLER_POR_TAP"} { return fillerObj }
    }
    if {$object eq "porObj"} {
        switch -- $attr {
            .base_cell.name { return simple_por }
            .orient { return mx }
            .location { return {{3281.640 245.960}} }
        }
    }
    if {$object eq "fillerObj"} {
        switch -- $attr {
            .base_cell.name {
                if {$mode eq "wrong_master"} { return sky130_ef_io__com_bus_slice_10um }
                return $filler_master
            }
            .orient { if {$mode eq "wrong_orientation"} { return r0 }; return r180 }
            .bbox { return {{3264.0 0.0 3284.0 197.965}} }
        }
    }
    if {$attr eq "-if" && $object eq "wireObj"} { return wireObj }
    if {$attr eq "-if" && $object eq "oldVia"} {
        if {$mode eq "wrong_net"} { return {} }; return oldVia
    }
    error "Unexpected DB query: $object $args"
}
proc get_obj_in_area {args} {
    global mode
    if {[lsearch -exact $args special_wire] >= 0} { return wireObj }
    if {$mode in {existing wrong_net}} { return oldVia }
    return {}
}
proc create_via_definition {args} {
    set i [lsearch -exact $args -row_column]
    if {[lindex $args [expr {$i+1}]] ne "4 1"} { error "Wrong array" }
    return masterObj
}
proc create_via {args} {
    global created
    incr created
    set i [lsearch -exact $args -location]
    lassign [lindex $args [expr {$i+1}]] x y
    if {abs($x-3277.200)>0.000001 || abs($y-177.890)>0.000001} { error "Wrong via location" }
    set i [lsearch -exact $args -net]
    if {[lindex $args [expr {$i+1}]] ne "VDDIO"} { error "Wrong via net" }
    return newVia
}
'''
    command = f"set mode {mode}\nset filler_master {filler_master}\n" + stub + f"\nset status [catch {{source {{{hook}}}}} message]\n"
    if mode in ("wrong_orientation", "wrong_net", "wrong_master"):
        command += 'if {!$status || $created != 0} { error "Guard did not reject the change" }\n'
        command += ('if {![string match {*R180*} $message]} { error $message }\n' if mode in ("wrong_orientation", "wrong_master")
                    else 'if {![string match {*Another net*} $message]} { error $message }\n')
    else:
        command += 'if {$status} { error $message }\n'
        command += f"source {{{hook}}}\n"
        command += f'if {{$created != {1 if mode == "new" else 0}}} {{ error "Duplicate/missing via creation" }}\n'
    command += 'puts "TEST_OK"\n'
    result = subprocess.run([executable], input=command, text=True, capture_output=True)
    assert result.returncode == 0 and result.stderr == "", result.stderr
    assert "TEST_OK" in result.stdout


@pytest.mark.parametrize("shape", ["", "+ SHAPE IOWIRE "])
def test_por_via_def_checker_accepts_exported_shape_and_rejects_bad_repairs(tmp_path, shape):
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-por-power-repair.py"))
    line = f"  + FIXED met4 0 {shape}( 3277200 177890 ) M3M4_PR_12\n"
    text = ("VIAS 1 ;\n- M3M4_PR_12\n + VIARULE M3M4_PR\n + CUTSIZE 200 200\n"
            " + LAYERS met3 via3 met4\n + CUTSPACING 200 200\n"
            " + ENCLOSURE 65 100 65 100\n + ROWCOL 4 1\n ;\nEND VIAS\n"
            "SPECIALNETS 1 ;\n- VDDIO\n" + line + " ;\nEND SPECIALNETS\n")
    path = tmp_path / "ChipTop.def"
    path.write_text(text)
    assert helper["check_def_via"](path) == {
        "net": "VDDIO", "via_def": "M3M4_PR_12", "location_um": [3277.2,177.89]}
    for bad in (text.replace("- VDDIO", "- VSS"), text.replace(line, line + line),
                text.replace("3277200", "3277201"), text.replace("ROWCOL 4 1", "ROWCOL 1 4"),
                text.replace("LAYERS met3 via3 met4", "LAYERS met2 via2 met3")):
        path.write_text(bad)
        with pytest.raises(ValueError):
            helper["check_def_via"](path)


def test_sram_bundle_blackboxing_preserves_port_order(tmp_path, monkeypatch):
    source = tmp_path / "sram22.spice"
    text = (
        ".SUBCKT bitcell BL BR VDD VSS\nM0 BL BR VSS VSS nfet_01v8\n.ENDS\n"
        ".SUBCKT sram22_test clk din[1] din[0]\n"
        "+ dout[1] dout[0] VDD VSS\nX0 din[0] dout[0] VDD VSS bitcell\n.ENDS\n"
    )
    source.write_text(text)
    monkeypatch.setattr(SKY130Tech, "sky130_sram_names", staticmethod(lambda: ["sram22_test"]))
    tool = make_tool(tmp_path, {"technology.sky130.sram22_sky130_macros": str(tmp_path)})
    control = Path(tool.lvs_ctl_file)
    control.write_text(f'schematic_path "{source}" spice;\nschematic_path "io.spice" spice;\n')
    pegasus_lvs_blackbox_srams(tool)
    pegasus_lvs_blackbox_srams(tool)
    inputs = [match[1] for match in SCHEMATIC_PATH.finditer(control.read_text())]
    assert str(source) not in inputs
    assert "io.spice" in inputs
    stub = (tmp_path / "sram22.blackboxes.cdl").read_text()
    blocks = list(spice_subcircuits(stub))
    assert len(blocks) == 1
    assert blocks[0].header.split() == [
        ".SUBCKT", "sram22_test", "clk", "din[1]", "din[0]", "+",
        "dout[1]", "dout[0]", "VDD", "VSS",
    ]
    assert "bitcell" not in stub
    assert control.read_text().count("lvs_black_box sram22_test -gray;") == 1
    assert source.read_text() == text


def test_custom_level_shifter_is_the_only_definition(tmp_path, monkeypatch):
    hvl = tmp_path / "libs.ref/sky130_fd_sc_hvl/spice/sky130_fd_sc_hvl.spice"
    hvl.parent.mkdir(parents=True)
    hvl.write_text(
        ".subckt sky130_fd_sc_hvl__lsbufhv2lv_1 A X\nM0 X A 0 0 nfet_01v8\n.ends\n"
        ".subckt por_buffer A X VDD VSS\nM1 X A VSS VSS nfet_01v8\n.ends\n"
    )
    custom = tmp_path / "modified.spice"
    custom.write_text(".subckt sky130_fd_sc_hvl__lsbufhv2lv_1 A X VDD VSS VNB VPB LVPWR\n.ends\n")
    monkeypatch.setattr(SKY130Tech, "sky130_sram_primitive_names", staticmethod(lambda *_: []))
    monkeypatch.setattr(SKY130Tech, "sky130_por_primitive_names", staticmethod(lambda *_: [str(hvl)]))
    tool = make_tool(tmp_path, {
        "technology.sky130.sky130A": str(tmp_path),
        "technology.sky130.misc_tapeout_collateral": str(tmp_path),
    })
    control = Path(tool.lvs_ctl_file)
    control.write_text(f'schematic_path "{custom}" spice;\nschematic_path "{hvl}" spice;\n')
    pegasus_lvs_add_130a_primitives(tool)
    pegasus_lvs_add_130a_primitives(tool)
    paths = [Path(match[1]) for match in SCHEMATIC_PATH.finditer(control.read_text())]
    definitions = [cell for path in paths for cell in spice_subcircuits(path.read_text())]
    assert [cell.name for cell in definitions].count("sky130_fd_sc_hvl__lsbufhv2lv_1") == 1
    assert next(cell for cell in definitions if cell.name.endswith("lsbufhv2lv_1")).header.endswith("VNB VPB LVPWR")
    assert "por_buffer" in [cell.name for cell in definitions]
    assert hvl not in paths
    assert len(paths) == len(set(paths))
    assert control.read_text().count("lvs_inconsistent_reduction_threshold -none;") == 1


@pytest.fixture(scope="module")
def chip_driver():
    return runpy.run_path(str(Path(__file__).resolve().parents[2] / "hammer-driver"))


def test_verification_uses_replacement_gds(tmp_path, chip_driver):
    tool = make_tool(tmp_path, {"technology.sky130.use_io_cells": True})
    tool.layout_file = str(tmp_path / "ChipTop.gds")
    replacement = tmp_path / "ChipTop_drc_lvs.gds"
    with pytest.raises(FileNotFoundError, match="Regenerate"):
        chip_driver["use_drc_lvs_gds"](tool)
    replacement.touch()
    chip_driver["use_drc_lvs_gds"](tool)
    chip_driver["use_drc_lvs_gds"](tool)
    assert tool.layout_file == str(replacement)
    tool._sky130_use_io_cells = False
    tool.layout_file = str(tmp_path / "block.gds")
    chip_driver["use_drc_lvs_gds"](tool)
    assert tool.layout_file.endswith("block.gds")


def test_netlist_override_retains_technology_exclusions(tmp_path, chip_driver):
    tool = make_tool(tmp_path, {"technology.sky130.use_io_cells": True})
    tool.top_module = "ChipTop"
    tool.output_netlist_filename = str(tmp_path / "ChipTop.lvs.v")
    tool.get_physical_only_cells = lambda: ["FILL1", "FILL_DECAP16", "ANTENNA", "user_physical_cell"]
    commands = []
    tool.append = commands.append
    chip_driver["write_chiptop_netlist_with_pg_pins"](tool)
    excluded = commands[0].split("-exclude_insts_of_cells {", 1)[1].split("}", 1)[0].split()
    assert {"FILL1", "FILL_DECAP16", "ANTENNA", "user_physical_cell"} <= set(excluded)
    assert "sky130_ef_io__corner_pad" in excluded
    assert "sky130_fd_sc_hd__diode_2" not in excluded
    assert "TIELO" not in excluded


def test_nc_supply_export_copy_is_scoped_idempotent_and_rejects_conflicts():
    helper = runpy.run_path(str(Path(__file__).resolve().parents[2] / "sky130-chip-io-lvs.py"))
    repair = helper["complete_nc_supplies"]
    untouched = (
        "sky130_ef_io__gpiov2_pad_wrapped \\iocell_clock/iocell (.PAD(clock));\n"
        "TIELO \\nc_3/tie (.Y(signal));\n"
    )
    text = untouched + "sky130_ef_io__gpiov2_pad_wrapped \\nc_3/iocell (.PAD(pad_nc_3), .VDDA(VDDA));\n"
    output, repairs = repair(text)
    assert output.startswith(untouched)
    assert len(repairs) == 1
    assert len(repairs["\\nc_3/iocell"]) == 9
    assert ".PAD(pad_nc_3)" in output and output.count(".VDDA(VDDA)") == 1
    assert ".VDDIO_Q(VDDIO)" in output and ".VSSIO_Q(VSS)" in output
    assert repair(output) == (output, {})
    with pytest.raises(ValueError, match="Conflicting VDDIO"):
        repair(text.replace(".VDDA(VDDA)", ".VDDIO(VDD)"))


def test_cpf_nc_domain_and_diagnostic_pg_completion_use_the_same_supply_intent():
    root = Path(__file__).resolve().parents[2]
    helper = runpy.run_path(str(root / "sky130-chip-io-lvs.py"))
    cpf = (root / "sky130.cpf").read_text()
    io_domain = cpf.split("create_power_domain -name IO -instances", 1)[1].split("create_nominal_condition", 1)[0]
    assert "find_design_objects nc_*/iocell -hierarchical -object inst -pattern_type cell" in io_domain
    for pin, net in helper["IO_SUPPLIES"].items():
        statement = next(line for line in cpf.splitlines()
                         if line.startswith(f"create_global_connection -domain IO -net {net} "))
        pins = statement.split("-pins {", 1)[1].split("}", 1)[0].split()
        assert pin in pins


@pytest.mark.skipif(shutil.which("tclsh") is None, reason="Tcl interpreter unavailable")
def test_quiet_supply_tie_is_scoped_guarded_and_created_once(chip_driver, tmp_path):
    tool = make_tool(tmp_path, {"technology.sky130.use_io_cells": True})
    commands = []
    tool.append = commands.append
    chip_driver["tie_quiet_vddio_rail"](tool)
    assert len(commands) == 1
    tcl = tmp_path / "quiet-tie.tcl"
    tcl.write_text(commands[0])
    script = r'''
set test_shapes {}
set test_insts {arbitrary_n arbitrary_s arbitrary_e arbitrary_w separate_domain}
array set orient {arbitrary_n r0 arbitrary_s r180 arbitrary_e r270 arbitrary_w r90 separate_domain r0}
proc get_db {object attr args} {
    if {$object eq "insts"} {return $::test_insts}
    if {$attr eq ".pg_pins"} {
        return "$object:[expr {[string match *VDDIO_Q* $args] ? {Q} : {M}}]"
    }
    if {$attr eq ".pg_base_pin.physical_pins.layer_shapes"} {return $object:layers}
    if {$attr eq ".shapes"} {
        if {[string match *:Q:layers $object]} {return Qshape}
        return {Mshape_lower Mshape_upper}
    }
    if {$attr eq ".type"} {return rect}
    if {$attr eq ".rect"} {
        switch $object {
            Qshape {return {{0 62.05 20 66.5}}}
            Mshape_lower {return {{0 17.75 20 22.4}}}
            Mshape_upper {return {{0 68 20 92.965}}}
            default {return $::wire_rect($object)}
        }
    }
    if {$attr eq ".net"} {
        if {$object eq "separate_domain:Q"} {return quietNet}
        return supplyNet
    }
    if {$attr eq ".name"} {
        if {$object eq "supplyNet"} {return CUSTOM_IO_SUPPLY}
        return $object
    }
    error "Unexpected DB query: $object $attr $args"
}
proc get_transform_shapes {args} {
    set inst [lindex $args 1]
    lassign [lindex $args 3] x0 y0 x1 y1
    switch $::orient($inst) {
        r0   {return [list [expr {$x0+204}] [expr {$y0+4990.035}] [expr {$x1+204}] [expr {$y1+4990.035}]]}
        r180 {return [list [expr {120-$x1}] [expr {197.965-$y1}] [expr {120-$x0}] [expr {197.965-$y0}]]}
        r90  {return [list [expr {197.965-$y1}] [expr {$x0+300}] [expr {197.965-$y0}] [expr {$x1+300}]]}
        r270 {return [list [expr {$y0+9802.035}] [expr {520-$x1}] [expr {$y1+9802.035}] [expr {520-$x0}]]}
    }
}
proc get_obj_in_area {args} {return [array names ::wire_rect]}
proc create_shape {args} {
    if {[lindex $args 1] ne "CUSTOM_IO_SUPPLY" || [lindex $args 3] ne "met4"} {error "Wrong net/layer"}
    set obj wire[llength $::test_shapes]
    set ::wire_rect($obj) [lindex $args 5]
    lappend ::test_shapes $args
    return $obj
}
'''
    script += f"source {{{tcl}}}\nsource {{{tcl}}}\n"
    script += '''
if {[llength $test_shapes] != 4} {error "Missed an orientation, duplicated a tie, or tied separate supplies"}
set shape [lindex $test_shapes 0]
foreach actual [lindex $shape 5] expected {213.5 5055.535 214.5 5059.035} {
    if {abs($actual-$expected) > 0.000001} {error "Wrong tie position"}
}
foreach shape [lrange $test_shapes 1 end] expected {{109.5 128.965 110.5 132.465} {9867.535 509.5 9871.035 510.5} {128.965 309.5 132.465 310.5}} {
    foreach actual [lindex $shape 5] coordinate $expected {
        if {abs($actual-$coordinate) > 0.000001} {error "Wrong rotated tie position"}
    }
}
if {[llength [sky130_quiet_bridge {0 0 20 2} {0 1 20 3}]] != 2} {error "Overlapping pins not recognized"}
if {[sky130_quiet_bridge {0 0 2 2} {5 5 7 7}] ne ""} {error "Accepted a diagonal bridge"}
puts "QUIET_TIE_VALIDATED"
'''
    result = subprocess.run([shutil.which("tclsh")], input=script, text=True,
                            capture_output=True, check=True)
    assert "QUIET_TIE_VALIDATED" in result.stdout, result.stderr
    assert result.stderr == "", result.stderr
    tool._sky130_use_io_cells = False
    chip_driver["tie_quiet_vddio_rail"](tool)
    assert len(commands) == 1


def test_mixed_profile_adds_guarded_por_via_to_export_hook(tmp_path, chip_driver):
    tool = make_tool(tmp_path, {"technology.sky130.use_io_cells": True,
                               "technology.sky130.lvs_mixed_library_compatibility": True})
    commands = []
    tool.append = commands.append
    chip_driver["tie_quiet_vddio_rail"](tool)
    root = Path(__file__).resolve().parents[2]
    assert commands == [f"source {{{root / 'sky130-quiet-vddio.tcl'}}}",
                        f"source {{{root / 'sky130-por-vddio.tcl'}}}"]


def test_chip_verification_stream_uses_configured_por(tmp_path, chip_driver):
    settings = {
        "technology.sky130.use_io_cells": True,
        "par.inputs.gds_merge": True,
        "par.inputs.gds_precision_mode": "auto",
    }
    tool = Innovus()
    tool.get_setting = settings.__getitem__
    tool.hierarchical_mode = HierarchicalMode.Flat
    tool.run_dir = str(tmp_path)
    tool.top_module = "ChipTop"
    tool.get_gds_map_file = lambda: None
    por = tmp_path / "simple_por.gds"
    class Technology:
        def read_libs(self, *args):
            return ["stdcells.gds", str(por)]
    tool.technology = Technology()
    commands = []
    tool.verbose_append = commands.append
    write_layout = chip_driver["write_chiptop_drc_lvs_layout"]
    write_layout(tool)
    assert str(por) in commands[-1]
    assert "/tools/C/rohankumar" not in commands[-1]
    assert "stdcells.gds" in commands[-1]


def test_missing_verilog_masters_are_not_ignored(tmp_path, chip_driver):
    tool = make_tool(tmp_path, {})
    control = Path(tool.lvs_ctl_file)
    control.write_text(
        'schematic_path "chip.v" verilog -detect_buses -ignore_instances_with_missing_cell_master;\n'
    )
    chip_driver["require_lvs_cell_masters"](tool)
    assert control.read_text() == 'schematic_path "chip.v" verilog -detect_buses;\n'


def test_cadence_antenna_cell_is_selected():
    tool = Innovus()
    tool.get_setting = {"technology.sky130.stdcell_library": "sky130_scl"}.__getitem__
    tool.hierarchical_mode = HierarchicalMode.Flat
    commands = []
    tool.append = commands.append
    sky130_innovus_settings(tool)
    assert 'set_db route_antenna_cell_name "ANTENNA"' in "\n".join(commands)


def test_translation_preserves_units_fingers_and_parameter_scope(tmp_path):
    source = tmp_path / "cells.spice"
    source.write_text(
        ".subckt amp D G S B nw=0.74 nm=3\n"
        "XT D G S B sky130_fd_pr__nfet_01v8 w=1.68 l=0.15 nf=4 m=2 mult=3\n"
        "XP D G S B sky130_fd_pr__pfet_01v8 w=nw l=0.15 m=nm\n"
        "XR D S B sky130_fd_pr__res_xhigh_po w=690000u l=25\n"
        "XC D S sky130_fd_pr__cap_mim_m3_1 w=30 l=40 mf=2\n"
        "XD D S sky130_fd_pr__diode_pd2nw_05v5 area=90e12 perim=132e6\n"
        ".ends\n"
        ".subckt cadence D G S B\nM0 D G S B nfet_01v8 W=760n L=150n\n.ends\n"
        ".subckt native D G S B\nM0 D G S B sky130_fd_pr__nfet_01v8 W=760n L=150n\n.ends\n"
        ".subckt metal A B\nR0 A B sky130_fd_pr__res_generic_m1 W=0.4 L=0.01\n"
        "R1 A B sky130_fd_pr__res_generic_m5 w=2.5385e+08u l=100000u\n"
        "R2 A B res_generic_m3 W=760n L=150n\n.ends\n"
    )
    out = tmp_path / "translated.cdl"
    manifest = translate_libraries([source], out)
    text = out.read_text()
    assert "nfet_01v8 L=1.5e-07 W=1.68e-06 M=8" in text
    assert "W='(nw)*1e-06' M='(nm)*(1)'" in text
    assert "res_xhigh_po_0p69 M=1 $W=6.9e-07 $L=2.5e-05 $SUB=B" in text
    assert "cap_mim_m3__base L=4e-05 W=3e-05 M=1" in text
    assert "diode_pd2nw_05v5 AREA=90 PJ=132 M=1" in text
    assert "M0 D G S B nfet_01v8 W=760n L=150n" in text
    assert "M0 D G S B nfet_01v8 W=760n L=150n" in text
    assert "R0 A B res_generic_m1 W=4e-07 L=1e-08" in text
    assert "R1 A B res_generic_m5 w=0.00025385 l=1e-07" in text
    assert "R2 A B res_generic_m3 W=760n L=150n" in text
    assert manifest["cell_count"] == 4
    assert json.loads(out.with_suffix(".json").read_text()) == manifest


def test_translation_rejects_unknown_primitives_and_include_cycles(tmp_path):
    source = tmp_path / "cells.spice"
    source.write_text(".subckt cell A B\nX0 A B sky130_fd_pr__unknown\n.ends\n")
    with pytest.raises(ValueError, match="Unmapped Sky130 primitive"):
        translate_libraries([source], tmp_path / "out.cdl")
    source.write_text('.include "cells.spice"\n')
    with pytest.raises(ValueError, match="Recursive SPICE include"):
        translate_libraries([source], tmp_path / "out.cdl")


def test_esd_subtype_experiment_keeps_regular_hv_mos_strictly_distinct(tmp_path):
    source = tmp_path / "esd.spice"
    source.write_text(
        ".subckt cell D G S B\n"
        "XESD D G S B sky130_fd_pr__esd_nfet_g5v0d10v5 w=5.4 l=0.6\n"
        "XPESD D G S B sky130_fd_pr__esd_pfet_g5v0d10v5 w=5.4 l=0.6\n"
        "XREG D G S B sky130_fd_pr__nfet_g5v0d10v5 w=5.4 l=0.6\n"
        ".ends\n"
    )
    output = tmp_path / "esd.cdl"
    translate_libraries([source], output, preserve_esd_subtypes=True)
    text = output.read_text()
    assert "M__sky130_XESD D G S B nfet_g5v0d10v5_esd L=6e-07 W=5.4e-06 M=1" in text
    assert "M__sky130_XPESD D G S B pfet_g5v0d10v5_esd L=6e-07 W=5.4e-06 M=1" in text
    assert "M__sky130_XREG D G S B nfet_g5v0d10v5 L=6e-07 W=5.4e-06 M=1" in text
    translate_libraries([source], output)
    assert "M__sky130_XESD D G S B nfet_g5v0d10v5 L=6e-07 W=5.4e-06 M=1" in output.read_text()


def test_cached_pegasus_deck_is_used_without_changing_source_setting(tmp_path):
    original = (
        "not pwell_all_1 ptub -outputlayer pwell_all_2\n"
        "OR pwell_in pwell_all_2 pwell_all\n"
        "select -interact poly_in poly_res -outputlayer prec_resistor_poly\n"
        "not poly_in prec_resistor_poly -outputlayer poly\n"
        "NOT areaid.de nwell -outputlayer pw_dio\n"
    )
    source = tmp_path / "original.pvl"
    source.write_text(original)
    settings = {"vlsi.core.lvs_tool": "hammer.lvs.pegasus",
                "technology.sky130.lvs_deck": str(source)}
    tech = SKY130Tech()
    tech.get_setting = settings.__getitem__
    tech.cache_dir = str(tmp_path / "tech-cache")
    tech.logger = HammerVLSILogging.context("sky130-test")
    tech.config = TechJSON(name="sky130", lvs_decks=[
        LVSDeck(tool_name="pegasus", deck_name="pegasus_lvs", path=str(source)),
    ])
    tech.setup_pegasus_lvs_deck()
    tech.setup_pegasus_lvs_deck()
    deck = tech.get_lvs_decks_for_tool("pegasus")[0]
    assert Path(deck.path).parent == Path(tech.cache_dir)
    assert "or pwell_in pwell_all_2 ptub -outputlayer pwell_all" in Path(deck.path).read_text()
    assert "device R (res_generic_po)" in Path(deck.path).read_text()
    assert "select -interact SKY130_IO_PW_MARKER (and nsdm diff) -outputlayer pw_dio" in Path(deck.path).read_text()
    assert source.read_text() == original
    assert settings["technology.sky130.lvs_deck"] == str(source)
    assert json.loads(tech.config.model_dump_json())["lvs_decks"][0]["path"] == deck.path
    source.write_text("different deck\n")
    with pytest.raises(ValueError, match="Unrecognized Pegasus pwell"):
        tech.setup_pegasus_lvs_deck()


def test_generic_poly_patch_preserves_precision_rules_and_rejects_other_decks():
    precision = 'device R (res_xhigh_po_0p69) precision_body terminals (P) terminals (N)\n'
    original = (
        "select -interact poly_in poly_res -outputlayer prec_resistor_poly\n\n"
        "not poly_in prec_resistor_poly -outputlayer poly\n" + precision
    )
    patched = patch_pegasus_generic_poly(original)
    assert precision in patched
    assert "(or rpm urpm) -outputlayer prec_resistor_poly" in patched
    assert "not (and poly_in poly_res) (or rpm urpm) -outputlayer generic_poly_resistor" in patched
    assert patch_pegasus_generic_poly(patched) == patched
    with pytest.raises(ValueError, match="Unrecognized Pegasus marked-poly"):
        patch_pegasus_generic_poly("different deck\n")
    with pytest.raises(ValueError, match="already defines"):
        patch_pegasus_generic_poly(original + 'device R (res_generic_po) other_rule\n')


def test_pw_diode_patch_preserves_valid_bodies_nw_devices_and_checks_deck_revision():
    unchanged = (
        "AND areaid.de nwell -outputlayer nw_dio\n"
        "AND pw_dio (AND nsdm diff) -outputlayer PW_SD\n"
        "device D (diode_pw2nd_05v5) diode_pw2nd_05v5_rec pwell_all (PLUS) nsd (MINUS) <PW_SD>\n"
        "device D (diode_pd2nw_05v5) diode_pd2nw_05v5_rec psd (PLUS) nwell (MINUS) <NW_SD>\n"
    )
    original = "NOT areaid.de nwell -outputlayer pw_dio\n" + unchanged
    patched = patch_pegasus_pw_diode(original)
    assert unchanged in patched
    assert "not areaid.de nwell -outputlayer SKY130_IO_PW_MARKER" in patched
    assert "select -interact SKY130_IO_PW_MARKER (and nsdm diff) -outputlayer pw_dio" in patched
    assert patch_pegasus_pw_diode(patched) == patched
    with pytest.raises(ValueError, match="Unrecognized Pegasus PW diode"):
        patch_pegasus_pw_diode("different deck\n")
    with pytest.raises(ValueError, match="Expected one Pegasus PW diode"):
        patch_pegasus_pw_diode(original + original)


def test_translation_hook_replaces_model_imports(tmp_path, monkeypatch):
    cells = tmp_path / "cells.spice"
    cells.write_text(".subckt cell D G S B\nX0 D G S B sky130_fd_pr__nfet_01v8 w=1 l=0.15\n.ends\n")
    simulation = tmp_path / "sky130_fd_pr__nfet_01v8.pm3.spice"
    simulation.write_text("simulation-only content\n")
    monkeypatch.setattr("hammer.technology.sky130.pegasus_lvs_add_130a_primitives", lambda _: True)
    tool = make_tool(tmp_path, {"technology.sky130.lvs_blackbox_srams": False})
    tool.logger = HammerVLSILogging.context("translation-test")
    control = Path(tool.lvs_ctl_file)
    control.write_text(f'schematic_path "{cells}" spice;\nschematic_path "{simulation}" spice;\n'
                       'schematic_path "chip.v" verilog -detect_buses;\nlayout_primary ChipTop;\n')
    pegasus_lvs_prepare_schematic(tool)
    pegasus_lvs_prepare_schematic(tool)
    assert len(list(SCHEMATIC_PATH.finditer(control.read_text()))) == 1
    assert 'verilog -detect_buses;' in control.read_text()
    assert 'layout_primary ChipTop;' in control.read_text()
    output = tmp_path / "sky130.pegasus.lvs.cdl"
    assert "simulation-only content" not in output.read_text()
    assert "nfet_01v8 L=1.5e-07 W=1e-06 M=1" in output.read_text()


@pytest.mark.parametrize("body,ports,filtered", [
    ("* documented placeholder\n", "NEG POS", True),
    ("R0 NEG POS 1k\n", "NEG POS", False),
    ("", "NEG POS BULK", False),
])
@pytest.mark.parametrize("cell", ["sky130_fd_io__condiode", "sky130_fd_io__com_pad"])
def test_io_placeholder_filter_requires_empty_two_pin_definition(tmp_path, monkeypatch, body, ports, filtered, cell):
    cells = tmp_path / "io.spice"
    original = f".subckt {cell} {ports}\n{body}.ends\n"
    cells.write_text(original)
    monkeypatch.setattr("hammer.technology.sky130.pegasus_lvs_add_130a_primitives", lambda _: True)
    tool = make_tool(tmp_path, {"technology.sky130.lvs_blackbox_srams": False})
    tool.logger = HammerVLSILogging.context("io-placeholder-test")
    control = Path(tool.lvs_ctl_file)
    control.write_text(f'schematic_path "{cells}" spice;\n')
    pegasus_lvs_prepare_schematic(tool)
    pegasus_lvs_prepare_schematic(tool)
    rule = f"lvs_filter_device {cell} -open -source;"
    assert control.read_text().count(rule) == int(filtered)
    assert (f"lvs_black_box {cell} -source;" in control.read_text()) == filtered
    assert f".subckt {cell}" in (tmp_path / "sky130.pegasus.lvs.cdl").read_text()
    assert cells.read_text() == original


@pytest.mark.parametrize("primary", ["ChipTop", "sky130_fd_io__gpiov2_amux"])
def test_io_hierarchy_policy_preserves_other_cells_and_the_primary(tmp_path, monkeypatch, primary):
    names = [*IO_HIERARCHY_EXPANSIONS, "CLKINVX1", "sram22_test", "sky130_fd_io__inv_1"]
    cells = tmp_path / "cells.spice"
    cells.write_text("".join(f".subckt {name} A B\nR0 A B 1k\n.ends\n" for name in names))
    monkeypatch.setattr("hammer.technology.sky130.pegasus_lvs_add_130a_primitives", lambda _: True)
    tool = make_tool(tmp_path, {"technology.sky130.lvs_blackbox_srams": False})
    tool.top_module = primary
    tool.logger = HammerVLSILogging.context("io-hierarchy-test")
    control = Path(tool.lvs_ctl_file)
    control.write_text(f'schematic_path "{cells}" spice;\n')
    pegasus_lvs_prepare_schematic(tool)
    pegasus_lvs_prepare_schematic(tool)
    statements = [line for line in control.read_text().splitlines() if line.startswith("lvs_exclude_hcell")]
    assert len(statements) == 1
    excluded = set(statements[0].rstrip(";").split()[1:])
    assert excluded == set(IO_HIERARCHY_EXPANSIONS) - {primary}
    assert not excluded.intersection({"CLKINVX1", "sram22_test", "sky130_fd_io__inv_1"})
    # Expansion is a comparison instruction, not deletion from the schematic.
    assert len(list(spice_subcircuits((tmp_path / "sky130.pegasus.lvs.cdl").read_text()))) == len(names)
