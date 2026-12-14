from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import inspect
import re

import pytest

import relativity_kernel_dsl._ir_codegen_glsl as codegen
import relativity_kernel_dsl._ir_poc0_adapter as adapter
import relativity_kernel_dsl.scan_frontend as scan_frontend
import relativity_kernel_dsl.scan_lowering as scan_lowering
import relativity_kernel_dsl.scan_v1 as scan_v1
from relativity_kernel_dsl._ir_dump import dump_module
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl.scan_frontend import parse_scan_v1
from relativity_kernel_dsl.scan_lowering import ScanLoweringError, lower_scan_module


SOURCE = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
"""
DUMP_SHA256 = "00174c1c8d16fe65d882e68a2adb4592410d9474ef5fb0a34fbd2be6c2d7ac8d"
GLSL_SHA256 = "9b4ab057aa379a93e116f57498649d28be265094011b1561a7f23d9dfa86597e"


def _syntax():
    return parse_scan_v1(SOURCE, source_id="scan/canonical.rfrk")


def _module():
    return lower_scan_module(_syntax())


def test_scan_lowering_rejects_implausible_exact_direct_constructors_without_laundering() -> None:
    syntax = _syntax()
    entry = syntax.entries[0]
    statement = entry.statement
    attacks = (
        replace(syntax, source_id="C:/forged.rfrk"),
        replace(syntax, profile=("poc0", "legacy_fold")),
        replace(syntax, fields=(syntax.fields[0], replace(syntax.fields[1], name=syntax.fields[0].name))),
        replace(syntax, entries=(replace(entry, parameters=()),)),
        replace(syntax, entries=(replace(entry, parameters=(replace(entry.parameters[0], type="i32"),)),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, count_name="other")),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, input_name="missing")),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, output_name=statement.input_name)),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, mode="arbitrary")),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, operator="multiply")),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, identity="0")),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, scope="workgroup")),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, order="reverse")),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, initialization="host")),)),
        replace(syntax, entries=(replace(entry, line=0),)),
        replace(syntax, entries=(replace(entry, statement=replace(statement, line=entry.line)),)),
    )
    for forged in attacks:
        with pytest.raises(ScanLoweringError, match="unsupported Scan-v1 syntax contract"):
            lower_scan_module(forged)
    assert lower_scan_module(syntax) == _module()


def test_scan_direct_backend_never_calls_standard_or_adapter_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module()

    def explode(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("forbidden fallback route called")

    monkeypatch.setattr(codegen, "compile_ir_kernel_direct", explode)
    monkeypatch.setattr(adapter, "compile_ir_kernel", explode)
    shader = codegen.compile_scan_ir_kernel_direct(module, module.entries[0])
    assert shader.glsl_source and shader.dispatch_param == "count"


def test_scan_modules_and_scan_backend_function_have_no_ast_legacy_reduce_or_fallback_imports() -> None:
    forbidden_import = re.compile(
        r"^\s*(?:from|import)\s+[^\n]*(?:ast_nodes|parser|legacy|reduce|_ir_poc0_adapter)",
        re.MULTILINE | re.IGNORECASE,
    )
    for module in (scan_frontend, scan_lowering, scan_v1):
        assert forbidden_import.search(inspect.getsource(module)) is None
    backend_source = inspect.getsource(codegen.compile_scan_ir_kernel_direct)
    assert "compile_ir_kernel_direct(" not in backend_source
    assert "compile_reduce_ir_kernel_direct(" not in backend_source
    assert "compile_ir_kernel(" not in backend_source


def test_scan_validation_dump_and_emission_are_repeated_concurrent_and_slice1_byte_stable() -> None:
    module = _module()

    def observe(_index: int) -> tuple[tuple[object, ...], str, str]:
        dumped = dump_module(module)
        glsl = codegen.compile_scan_ir_kernel_direct(module, module.entries[0]).glsl_source
        return validate_module(module), hashlib.sha256(dumped.encode("utf-8")).hexdigest(), hashlib.sha256(glsl.encode("utf-8")).hexdigest()

    with ThreadPoolExecutor(max_workers=8) as pool:
        observations = tuple(pool.map(observe, range(64)))
    assert len(set(observations)) == 1
    diagnostics, dump_hash, glsl_hash = observations[0]
    assert diagnostics == ()
    assert dump_hash == DUMP_SHA256
    assert glsl_hash == GLSL_SHA256
