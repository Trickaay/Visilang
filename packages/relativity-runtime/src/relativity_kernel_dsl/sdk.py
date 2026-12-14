"""Python integration preview for the existing, bounded numerical compiler.

This facade emits GLSL and runs the race-free TypedIR CPU reference subset.
It never launches native code, loads models, imports optional dependencies or
promotes source-generation evidence into an execution claim. Existing versioned
modules remain independent APIs with their existing contracts.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import math
import struct
from typing import Mapping, Sequence

from . import _ir_model as M
from ._ir_codegen_glsl import DirectShader, DirectGLSLError, compile_ir_kernel_direct
from ._ir_dump import dump_module
from ._ir_lowering import lower_module, IRLoweringError
from ._ir_validation import validate_module
from .lexer import LexError
from .parser import parse, ParseError
from .typed_ir_interpreter_v1 import execute_typed_ir_entry_v1, TypedIRInterpreterErrorV1


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    message: str
    source_id: str | None = None


class SDKError(ValueError):
    """Actionable failure with a stable diagnostic code."""

    def __init__(self, code: str, message: str, source_id: str | None = None):
        self.diagnostic = Diagnostic(code, message, source_id)
        super().__init__(f"{code}: {message}")


def capabilities() -> tuple[dict, ...]:
    """Describe this facade, not every experimental module in the repository.

    ``available`` means implemented by this Python interface. It is not a
    qualification result for the current host or for all supported inputs.
    """
    try:
        feature_vector_ready = importlib.metadata.version("cryptography") == "50.0.2"
    except importlib.metadata.PackageNotFoundError:
        feature_vector_ready = False
    return (
        {"id": "rfrk", "available": True, "execution_kind": "validation",
         "scope": "existing POC0 parser and TypedIR; no agent syntax"},
        {"id": "glsl", "available": True, "execution_kind": "source_generation",
         "scope": "direct GLSL source; no shader compiler or GPU invoked"},
        {"id": "reference", "available": True, "execution_kind": "reference",
         "scope": "bounded race-free TypedIR compute subset; CPU scalar arrays"},
        {"id": "recording", "available": False, "execution_kind": "recording",
         "scope": "use separately versioned recording modules; no facade adapter"},
        {"id": "native", "available": False, "execution_kind": "native",
         "scope": "no native executor exposed or qualified by this preview"},
        {"id": "msl", "available": False, "execution_kind": "source_generation",
         "scope": "legacy compiler.compile_module remains separate and requires external tools"},
        {"id": "tva-exact", "available": True, "execution_kind": "reference",
         "api": "relativity_kernel_dsl.structured_runtime.evaluate",
         "scope": "separate exact scalar TVA profile; backend='exact-reference'; no numerical SDK fallback"},
        {"id": "feature_vector-local", "available": feature_vector_ready, "execution_kind": "local_transport",
         "api": "relativity_kernel_dsl.feature_vector_transport.RuntimeReceiver",
         "requires": "cryptography==50.0.2",
         "scope": "explicit caller-owned key/state; float64 features; no network or automatic tool/provider integration"},
    )


def parse_source(source: str, *, source_id: str = "<python>") -> M.IRModule:
    """Parse and lower the existing .rfrk dialect into validated immutable IR."""
    if type(source) is not str or type(source_id) is not str or not source_id:
        raise SDKError("INVALID_SOURCE", "source and nonempty source_id must be strings")
    try:
        ir = lower_module(parse(source), source_id=source_id)
    except (LexError, ParseError, IRLoweringError, ValueError, TypeError) as exc:
        raise SDKError("INVALID_SOURCE", str(exc), source_id) from exc
    diagnostics = validate_module(ir)
    if diagnostics:
        first = diagnostics[0]
        raise SDKError(first.code, first.message, source_id)
    return ir


def validate_source(source: str, *, source_id: str = "<python>") -> tuple[Diagnostic, ...]:
    """Return the first parser/lowering/IR diagnostic, or an empty tuple.

    Successful validation does not guarantee eligibility for every target or
    the narrower reference interpreter; those routes validate independently.
    """
    try:
        parse_source(source, source_id=source_id)
    except SDKError as exc:
        return (exc.diagnostic,)
    return ()


@dataclass(frozen=True, slots=True)
class Artifact:
    ir: M.IRModule
    canonical_ir: str
    shaders: tuple[DirectShader, ...]
    target: str = "glsl"


def compile_source(source: str, *, target: str = "glsl", source_id: str = "<python>") -> Artifact:
    """Generate direct GLSL artifacts. This operation does not execute shaders."""
    if target != "glsl":
        raise SDKError("UNSUPPORTED_TARGET", f"target {target!r} is unavailable; use 'glsl'")
    ir = parse_source(source, source_id=source_id)
    try:
        shaders = tuple(compile_ir_kernel_direct(ir, entry) for entry in ir.entries)
    except (DirectGLSLError, ValueError, TypeError) as exc:
        raise SDKError("UNSUPPORTED_COMPILATION", str(exc), source_id) from exc
    return Artifact(ir, dump_module(ir), shaders)


def inspect_artifact(artifact: Artifact) -> dict:
    """Return JSON-ready entry and binding metadata with an explicit claim."""
    if type(artifact) is not Artifact:
        raise SDKError("INVALID_ARTIFACT", "expected an SDK Artifact")
    return {
        "schema": "relativity.python-sdk/artifact-v1", "target": artifact.target,
        "execution_kind": "source_generation", "native_execution_verified": False,
        "entries": [
            {"name": shader.name, "stage": shader.stage,
             "parameters": [[p.name, p.type] for p in shader.uniform_params],
             "dispatch_parameter": shader.dispatch_param, "local_size": shader.local_size,
             "bindings": [{"name": b.name, "dtype": b.elem_type,
                           "mode": b.mode, "binding": b.binding} for b in shader.bindings]}
            for shader in artifact.shaders
        ],
    }


_FORMAT = {"f32": "f", "i32": "i", "u32": "I"}


def _scalar(value, dtype: str, *, code: str):
    if dtype == "f32":
        if type(value) not in (float, int):
            raise SDKError(code, "f32 requires finite Python float or int, excluding bool")
        try:
            rounded = struct.unpack("<f", struct.pack("<f", value))[0]
        except (OverflowError, struct.error) as exc:
            raise SDKError(code, "value is outside finite f32 range") from exc
        if not math.isfinite(rounded):
            raise SDKError(code, "f32 values must be finite")
        return rounded
    if dtype in ("i32", "u32"):
        low, high = (-(2**31), 2**31 - 1) if dtype == "i32" else (0, 2**32 - 1)
        if type(value) is not int or not low <= value <= high:
            raise SDKError(code, f"{dtype} requires Python int in [{low}, {high}], excluding bool")
        return value
    raise SDKError(code, f"unsupported scalar dtype {dtype!r}; expected f32, i32 or u32")


@dataclass(frozen=True, slots=True)
class CPUArray:
    """Owned immutable CPU array; rank one, four-byte little-endian scalars.

    Input sequences are copied and f32 values are explicitly rounded to IEEE
    binary32. Arbitrary strides, borrowed buffers, device memory and DLPack are
    not accepted. Input arrays remain unchanged on success and failure. Their
    bytes live as long as this object does; synchronous execution returns new
    objects and has no external resource or synchronization obligation.
    """

    dtype: str
    data: bytes

    def __post_init__(self):
        if type(self.dtype) is not str or self.dtype not in _FORMAT:
            raise SDKError("INVALID_ARRAY", "dtype must be f32, i32 or u32")
        if type(self.data) is not bytes or len(self.data) % 4:
            raise SDKError("INVALID_ARRAY", "data must be immutable bytes with a multiple-of-four size")
        if self.dtype == "f32" and any(not math.isfinite(x[0]) for x in struct.iter_unpack("<f", self.data)):
            raise SDKError("INVALID_ARRAY", "f32 values must be finite")

    @classmethod
    def from_values(cls, values: Sequence, *, dtype: str) -> CPUArray:
        if type(values) not in (list, tuple):
            raise SDKError("INVALID_ARRAY", "values must be a Python list or tuple; copies are explicit")
        if type(dtype) is not str or dtype not in _FORMAT:
            raise SDKError("INVALID_ARRAY", "dtype must be f32, i32 or u32")
        packed = b"".join(struct.pack("<" + _FORMAT[dtype], _scalar(x, dtype, code="INVALID_ARRAY"))
                          for x in values)
        return cls(dtype, packed)

    @property
    def shape(self) -> tuple[int]:
        return (len(self.data) // 4,)

    @property
    def strides(self) -> tuple[int]:
        return (4,)

    def values(self) -> tuple:
        return tuple(x[0] for x in struct.iter_unpack("<" + _FORMAT[self.dtype], self.data))


@dataclass(frozen=True, slots=True)
class Execution:
    arrays: tuple[tuple[str, CPUArray], ...]
    entry: str
    execution_kind: str = "reference"
    native_execution_verified: bool = False

    def array(self, name: str) -> CPUArray:
        for key, value in self.arrays:
            if key == name:
                return value
        raise SDKError("UNKNOWN_RESOURCE", f"no returned resource named {name!r}")


def execute(artifact: Artifact, entry: str, *, backend: str,
            parameters: Mapping[str, object], arrays: Mapping[str, CPUArray]) -> Execution:
    """Execute a bounded reference entry with explicit backend and named inputs.

    All resources are copied, including read-only inputs. Alias relationships
    between argument arrays are intentionally not preserved. Only the selected
    entry's resource/parameter names may be supplied. No fallback is attempted.
    """
    if backend != "reference":
        raise SDKError("UNSUPPORTED_BACKEND", f"backend {backend!r} is unavailable; use 'reference'")
    if type(artifact) is not Artifact or type(artifact.ir) is not M.IRModule:
        raise SDKError("INVALID_ARTIFACT", "expected an SDK Artifact")
    if type(parameters) is not dict or type(arrays) is not dict:
        raise SDKError("INVALID_ARGUMENTS", "parameters and arrays must be Python dictionaries")
    selected = [e for e in artifact.ir.entries if e.display_name == entry]
    if type(entry) is not str or len(selected) != 1:
        raise SDKError("UNKNOWN_ENTRY", f"entry {entry!r} is unknown or ambiguous")
    selected = selected[0]
    if set(parameters) != {p.display_name for p in selected.parameters}:
        raise SDKError("INVALID_PARAMETERS", "parameter names must exactly match the selected entry")
    parameter_values = tuple(_scalar(parameters[p.display_name], p.type.kind.value,
                                     code="INVALID_PARAMETERS") for p in selected.parameters)
    declarations = {r.id: r for r in artifact.ir.resources}
    expected = {declarations[rid].display_name for rid in selected.resource_order}
    if set(arrays) != expected:
        raise SDKError("INVALID_ARRAYS", "resource names must exactly match the selected entry")
    supplied = []
    for rid in selected.resource_order:
        declaration = declarations[rid]
        value = arrays[declaration.display_name]
        if type(value) is not CPUArray or value.dtype != declaration.type.element.kind.value:
            raise SDKError("INVALID_ARRAYS", f"resource {declaration.display_name!r} has an unsupported dtype")
        supplied.append((rid, value.data))
    try:
        result = execute_typed_ir_entry_v1(artifact.ir, entry, parameter_values, tuple(supplied))
    except (TypedIRInterpreterErrorV1, ArithmeticError, ValueError, TypeError, KeyError) as exc:
        raise SDKError("REFERENCE_REJECTED", str(exc)) from exc
    output = dict(result.resources)
    return Execution(tuple((declarations[rid].display_name,
                            CPUArray(declarations[rid].type.element.kind.value, output[rid.value]))
                           for rid in selected.resource_order), entry)


__all__ = ("Artifact", "CPUArray", "Diagnostic", "Execution", "SDKError",
           "capabilities", "compile_source", "execute", "inspect_artifact",
           "parse_source", "validate_source")
