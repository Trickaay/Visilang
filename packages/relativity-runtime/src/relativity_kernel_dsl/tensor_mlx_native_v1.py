"""Native Apple/MLX probes for the TensorIR-v1 Mac continuation gates."""
from __future__ import annotations

import array
import ast
import base64
import csv
import ctypes
import ctypes.util
import importlib
import importlib.machinery
import importlib.util
import io
import hashlib
import json
import math
import os
import platform
import reprlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
import struct
import sys
import sysconfig
import tempfile
import types
from types import MappingProxyType

from .tensor_evidence_v1 import (
    ARTIFACT_MEDIA_V1, ARTIFACT_PATHS_V1, MAC_GATES_V1,
    REQUIRED_RELATIVE_PATHS_V1, MacTensorEvidenceTrustV1,
    TensorArtifactTrustV1, TensorEvidenceErrorV1, TensorEvidenceTrustV1,
    TensorProtectedSourceTrustV1, canonical_json_bytes_v1,
    read_tensor_evidence_bundle_v1,
)


MLX_DISTRIBUTION_VERSION_V1 = "0.32.2"
MLX_CORE_SHA256_V1 = "5ff77c777a73864d2af86defd61b141467746636f0047b76b66a7ae645fa12fb"
MLX_PYTHON_ASSET_SHA256_V1 = (
    ("mlx/_reprlib_fix.py",
     "f748ea4f10995bf30ed6ba76ed3539f23c18cdf541031e1c0968dd60dc98f723"),
    ("mlx/__array_api_info.py",
     "67bd1bf52f853f2ea96fd6d4f0c64435899f36292290e3d528327a799f863912"),
)
MLX_METADATA_SHA256_V1 = "d3454348122b9b131c3b8f97587635e0b13baa6d7805da27e1334d39214f1a41"
MLX_RECORD_SHA256_V1 = "b7777e284dfd357477b726f0032a5be36f97bf8ae7c24583d812b3960c4ed070"
MLX_METAL_METADATA_SHA256_V1 = "25e337174b2dfa59887a097701ebe1c9d57ab1c4ca993a512c554a5f399080b1"
MLX_METAL_RECORD_SHA256_V1 = "cd13296d3f6f7bb98b4a1c5b8ac6e7ca44e8b8083cd3a5c2bf00773cf3b92ff9"
MLX_NATIVE_ASSET_SHA256_V1 = (
    ("mlx/lib/libmlx.dylib",
     "d24c7a9b9d55a76bfd3bbcd1d042251a185cbadcb6340c3244a6ffa3dcb7c7e8"),
    ("mlx/lib/libjaccl.dylib",
     "9cfd72679ff35c593a1d46fd30d995cc4a131eed15733617efb1118001e74084"),
    ("mlx/lib/mlx.metallib",
     "dc59d1cceb1a5c7e578232e6e41e28e2c73c9463ac6dbc3886c3ee17ffc270ed"),
)
MLX_LOADED_IMAGE_CDHASH_SHA256_V1 = (
    ("mlx.core", "02e05d6b9299b16505f53a03fe2e9a74aca21b092d981d40585680af8e7cdfc2"),
    ("libmlx.dylib", "d01dafc31f4ce1dea8bea0fc91eacc109ff6168d71a9706a78d591adac98a8d5"),
    ("libjaccl.dylib", "dfb117fb425bdfaabe3a0b01b0b3f226dedaf7f6bf8f0e989caeaf21efc2cacb"),
)
DYLD_INJECTION_VARIABLES_V1 = (
    "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH", "DYLD_FALLBACK_FRAMEWORK_PATH",
    "DYLD_INSERT_LIBRARIES", "DYLD_IMAGE_SUFFIX",
    "DYLD_VERSIONED_LIBRARY_PATH", "DYLD_VERSIONED_FRAMEWORK_PATH",
    "DYLD_ROOT_PATH",
)
MLX_REQUIRED_MEMBERS_V1 = (
    "add", "array", "broadcast_to", "compile", "default_device", "divide",
    "eval", "exp", "float32", "matmul", "max", "mean", "multiply",
    "sqrt", "subtract", "sum", "swapaxes", "tanh",
)
_TRUSTED_MLX_CORE_MODULE_V1 = None
_TRUSTED_MLX_CORE_MEMBERS_V1 = None
_EXECUTED_SOURCE_CLOSURE_SHA256_V1 = None
_EXECUTED_SOURCE_CLOSURE_ROWS_V1 = None
_EXECUTED_RUNTIME_CLOSURE_SHA256_V1 = None
_EXECUTED_RUNTIME_CLOSURE_ROWS_V1 = None
_MLX_RUNTIME_ROOT_V1 = None
_CAPTURED_MLX_RUNTIME_FILES_V1 = None
_METALLIB_GUARD_V1 = None

_ISOLATED_WORKER_BOOTSTRAP_V1 = r'''import base64
import hashlib
import importlib
import importlib.machinery
import json
import sys
import types
from types import MappingProxyType

if sys.flags.isolated != 1 or sys.flags.no_site != 1:
    raise RuntimeError("isolated worker flags missing")
if any("site-packages" in item for item in sys.path):
    raise RuntimeError("isolated worker inherited site-packages")
request = json.loads(sys.stdin.buffer.read())
if type(request) is not dict:
    raise RuntimeError("invalid isolated worker request")
rows = request["source_closure"]
closure = {"schema": "relativity.tensor-mac-python-source-closure/v1",
           "sources": rows}
closure_bytes = (json.dumps(closure, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
if hashlib.sha256(closure_bytes).hexdigest() != request["source_closure_sha256"]:
    raise RuntimeError("isolated worker source closure mismatch")
row_by_path = {row["path"]: row for row in rows}
sources = {}
paths = {}
for entry in request["modules"]:
    source = base64.b64decode(entry["source_b64"], validate=True)
    row = row_by_path.get(entry["path"])
    if (type(row) is not dict or row.get("sha256") != hashlib.sha256(source).hexdigest()
            or row.get("size") != len(source)):
        raise RuntimeError("isolated worker module identity mismatch")
    sources[entry["module"]] = source
    paths[entry["module"]] = entry["path"]

class MemoryLoader:
    def __init__(self, fullname):
        self.fullname = fullname
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        module.__file__ = f"<verified-{paths[self.fullname]}>"
        exec(compile(sources[self.fullname], module.__file__, "exec"), module.__dict__)

class MemoryFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in sources:
            return importlib.machinery.ModuleSpec(
                fullname, MemoryLoader(fullname), origin=f"<verified-{paths[fullname]}>")
        return None

package = types.ModuleType("relativity_kernel_dsl")
package.__package__ = "relativity_kernel_dsl"
package.__path__ = []
package.__spec__ = importlib.machinery.ModuleSpec(
    "relativity_kernel_dsl", loader=None, is_package=True)
package.__spec__.submodule_search_locations = []
sys.modules["relativity_kernel_dsl"] = package
if "relativity_kernel_dsl" in sources:
    package.__file__ = f"<verified-{paths['relativity_kernel_dsl']}>"
    exec(compile(sources["relativity_kernel_dsl"], package.__file__, "exec"),
         package.__dict__)
sys.meta_path = [MemoryFinder(), importlib.machinery.BuiltinImporter,
                 importlib.machinery.FrozenImporter, importlib.machinery.PathFinder]
harness = importlib.import_module("relativity_kernel_dsl.tensor_mlx_native_v1")
harness._EXECUTED_SOURCE_CLOSURE_SHA256_V1 = request["source_closure_sha256"]
harness._EXECUTED_SOURCE_CLOSURE_ROWS_V1 = tuple(
    (row["path"], row["sha256"], row["size"]) for row in rows)
runtime_rows = request["runtime_closure"]
runtime_document = {"schema": "relativity.tensor-mac-mlx-runtime-closure/v1",
                    "artifacts": runtime_rows}
runtime_bytes = (json.dumps(runtime_document, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
if hashlib.sha256(runtime_bytes).hexdigest() != request["runtime_closure_sha256"]:
    raise RuntimeError("isolated worker runtime closure mismatch")
harness._EXECUTED_RUNTIME_CLOSURE_SHA256_V1 = request["runtime_closure_sha256"]
harness._EXECUTED_RUNTIME_CLOSURE_ROWS_V1 = tuple(
    (row["path"], row["sha256"], row["size"]) for row in runtime_rows)
harness._MLX_RUNTIME_ROOT_V1 = request["runtime_root"]
bundle = MappingProxyType({entry["path"]: base64.b64decode(
    entry["payload_b64"], validate=True) for entry in request["windows_bundle"]})
run = harness._run_tensor_mlx_mac_bundle_v1(
    bundle, request["reviewed_manifest_sha256"])
response = {
    "packets": [base64.b64encode(packet).decode("ascii") for packet in run.packets],
    "tool": run.mac_trust.tool,
    "harness_sha256": run.mac_trust.harness_sha256,
    "environment": list(run.mac_trust.environment),
    "source_closure": [list(row) for row in run.source_closure],
    "runtime_closure": [list(row) for row in run.runtime_closure],
}
sys.stdout.buffer.write((json.dumps(response, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False) + "\n").encode("ascii"))
'''


@dataclass(frozen=True, slots=True)
class TensorMLXMacRunV1:
    packets: tuple[bytes, ...]
    caller_trust: TensorEvidenceTrustV1
    mac_trust: MacTensorEvidenceTrustV1
    windows_bundle: MappingProxyType
    source_closure: tuple[tuple[str, str, int], ...]
    runtime_closure: tuple[tuple[str, str, int], ...]


def _mlx_distribution_root_v1() -> Path:
    if _MLX_RUNTIME_ROOT_V1 is not None:
        if type(_MLX_RUNTIME_ROOT_V1) is not str:
            raise RuntimeError("MLX core import identity mismatch")
        return Path(_MLX_RUNTIME_ROOT_V1).resolve()
    invoked_root = Path(sys.executable).parent.parent.resolve()
    if (invoked_root / "pyvenv.cfg").is_file():
        return (invoked_root / "lib" /
                f"python{sys.version_info.major}.{sys.version_info.minor}" /
                "site-packages").resolve()
    return Path(sysconfig.get_path("platlib")).resolve()


def _capture_mlx_runtime_closure_v1() -> tuple[
        Path, str, tuple[tuple[str, str, int], ...],
        tuple[tuple[str, bytes], ...], str]:
    root = _mlx_distribution_root_v1()
    package_root = (root / "mlx").resolve()
    try:
        package_root.relative_to(root)
        core_candidates = tuple(
            package_root / f"core{suffix}"
            for suffix in importlib.machinery.EXTENSION_SUFFIXES
            if (package_root / f"core{suffix}").is_file())
        if len(core_candidates) != 1:
            raise ValueError("missing or ambiguous MLX core extension")
        core_relative = core_candidates[0].relative_to(root).as_posix()
        expected = {
            "mlx-0.32.2.dist-info/METADATA": MLX_METADATA_SHA256_V1,
            "mlx-0.32.2.dist-info/RECORD": MLX_RECORD_SHA256_V1,
            "mlx_metal-0.32.2.dist-info/METADATA": MLX_METAL_METADATA_SHA256_V1,
            "mlx_metal-0.32.2.dist-info/RECORD": MLX_METAL_RECORD_SHA256_V1,
            core_relative: MLX_CORE_SHA256_V1,
            **dict(MLX_PYTHON_ASSET_SHA256_V1),
            **dict(MLX_NATIVE_ASSET_SHA256_V1),
        }
        captured = {}
        for relative, expected_sha256 in expected.items():
            path = (root / relative).resolve()
            path.relative_to(root)
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != expected_sha256:
                raise ValueError("unreviewed MLX runtime artifact")
            captured[relative] = payload
        core_rows = _wheel_record_rows_bytes_v1(
            captured["mlx-0.32.2.dist-info/RECORD"])
        metal_rows = _wheel_record_rows_bytes_v1(
            captured["mlx_metal-0.32.2.dist-info/RECORD"])
        for relative in (core_relative, *(name for name, _ in MLX_PYTHON_ASSET_SHA256_V1)):
            _assert_captured_record_entry_v1(core_rows, relative, captured[relative])
        for relative, _ in MLX_NATIVE_ASSET_SHA256_V1:
            _assert_captured_record_entry_v1(metal_rows, relative, captured[relative])
    except (AttributeError, ImportError, OSError, TypeError, ValueError) as error:
        raise RuntimeError("MLX core import identity mismatch") from error
    rows = tuple(sorted(
        (relative, hashlib.sha256(payload).hexdigest(), len(payload))
        for relative, payload in captured.items()))
    document = {
        "schema": "relativity.tensor-mac-mlx-runtime-closure/v1",
        "artifacts": [
            {"path": path, "sha256": digest, "size": size}
            for path, digest, size in rows],
    }
    digest = hashlib.sha256(canonical_json_bytes_v1(document)).hexdigest()
    if (_EXECUTED_RUNTIME_CLOSURE_ROWS_V1 is not None and
            (_EXECUTED_RUNTIME_CLOSURE_ROWS_V1 != rows or
             _EXECUTED_RUNTIME_CLOSURE_SHA256_V1 != digest)):
        raise RuntimeError("MLX runtime snapshot identity mismatch")
    return root, core_relative, rows, tuple(sorted(captured.items())), digest


def _wheel_record_rows_bytes_v1(payload: bytes) -> tuple[tuple[str, str, str], ...]:
    try:
        rows = tuple(tuple(row) for row in csv.reader(
            io.StringIO(payload.decode("utf-8"), newline="")))
    except (UnicodeError, csv.Error) as error:
        raise RuntimeError("MLX core import identity mismatch") from error
    if any(len(row) != 3 for row in rows):
        raise RuntimeError("MLX core import identity mismatch")
    return tuple((row[0], row[1], row[2]) for row in rows)


def _assert_captured_record_entry_v1(
        rows: tuple[tuple[str, str, str], ...], relative: str,
        payload: bytes) -> None:
    matches = [row for row in rows if row[0] == relative]
    digest = hashlib.sha256(payload).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    if (len(matches) != 1 or matches[0][1] != f"sha256={encoded}" or
            matches[0][2] != str(len(payload))):
        raise RuntimeError("MLX core import identity mismatch")


def _preflight_mlx_core_identity_v1() -> Path:
    """Resolve pinned MLX files directly, without invoking import discovery hooks."""
    global _CAPTURED_MLX_RUNTIME_FILES_V1
    try:
        if any(os.environ.get(name) for name in DYLD_INJECTION_VARIABLES_V1):
            raise ValueError("dynamic loader path injection")
        distribution_root, core_relative, _, runtime_files, _ = (
            _capture_mlx_runtime_closure_v1())
        _CAPTURED_MLX_RUNTIME_FILES_V1 = MappingProxyType(dict(runtime_files))
        package_root = (distribution_root / "mlx").resolve()
        for entry in sys.path:
            candidate = (Path(entry or os.getcwd()).resolve() / "mlx")
            if candidate.exists() and candidate.resolve() != package_root:
                raise ValueError("shadowed MLX package")
        if str(package_root) in sys.path_importer_cache:
            raise ValueError("preloaded MLX path importer")
        origin = (distribution_root / core_relative).resolve()
        origin.relative_to(package_root)
    except (AttributeError, ImportError, OSError, TypeError, ValueError) as error:
        raise RuntimeError("MLX core import identity mismatch") from error
    return origin


def _install_verified_metallib_guard_v1(runtime_root: Path) -> None:
    """Make MLX's path load consume the exact captured metallib bytes."""
    global _METALLIB_GUARD_V1
    if _CAPTURED_MLX_RUNTIME_FILES_V1 is None:
        raise RuntimeError("MLX runtime bytes were not captured")
    payload = _CAPTURED_MLX_RUNTIME_FILES_V1["mlx/lib/mlx.metallib"]
    digest = hashlib.sha256(payload).hexdigest()
    expected_path = str((runtime_root / "mlx/lib/mlx.metallib").resolve())
    if digest != dict(MLX_NATIVE_ASSET_SHA256_V1)["mlx/lib/mlx.metallib"]:
        raise RuntimeError("MLX metallib capture identity mismatch")
    if _METALLIB_GUARD_V1 is not None:
        if (_METALLIB_GUARD_V1["sha256"] != digest or
                _METALLIB_GUARD_V1["expected_path"] != expected_path):
            raise RuntimeError("MLX metallib guard identity mismatch")
        return
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("MLX metallib guard requires native Darwin arm64")
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        system = ctypes.CDLL(ctypes.util.find_library("System"))
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        device = metal.MTLCreateSystemDefaultDevice()
        if not device:
            raise ValueError("Metal device unavailable")
        objc.object_getClass.argtypes = [ctypes.c_void_p]
        objc.object_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.class_getInstanceMethod.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        objc.class_getInstanceMethod.restype = ctypes.c_void_p
        objc.method_getImplementation.argtypes = [ctypes.c_void_p]
        objc.method_getImplementation.restype = ctypes.c_void_p
        objc.method_getTypeEncoding.argtypes = [ctypes.c_void_p]
        objc.method_getTypeEncoding.restype = ctypes.c_char_p
        objc.class_replaceMethod.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
        objc.class_replaceMethod.restype = ctypes.c_void_p
        device_class = objc.object_getClass(device)
        file_selector = objc.sel_registerName(b"newLibraryWithFile:error:")
        data_selector = objc.sel_registerName(b"newLibraryWithData:error:")
        utf8_selector = objc.sel_registerName(b"UTF8String")
        method = objc.class_getInstanceMethod(device_class, file_selector)
        if not method:
            raise ValueError("Metal file-library method unavailable")
        encoding = objc.method_getTypeEncoding(method)
        if encoding != b"@32@0:8@16^@24":
            raise ValueError("unexpected Metal method ABI")
        original_address = objc.method_getImplementation(method)
        library_message_type = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
        path_message_type = ctypes.CFUNCTYPE(
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)
        data_message = library_message_type(("objc_msgSend", objc))
        path_message = path_message_type(("objc_msgSend", objc))
        object_message_type = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        object_message = object_message_type(("objc_msgSend", objc))
        name_selector = objc.sel_registerName(b"name")
        name_object = object_message(device, name_selector)
        encoded_name = path_message(name_object, utf8_selector) if name_object else None
        gpu_name = os.fsdecode(encoded_name) if encoded_name is not None else ""
        if not gpu_name.startswith("Apple "):
            raise ValueError("unexpected Metal GPU identity")
        original_message = library_message_type(original_address)
        backing = ctypes.create_string_buffer(payload)
        system.dispatch_data_create.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        system.dispatch_data_create.restype = ctypes.c_void_p
        dispatch_data = system.dispatch_data_create(
            ctypes.cast(backing, ctypes.c_void_p), len(payload), None, None)
        if not dispatch_data:
            raise ValueError("dispatch_data creation failed")
        state = {
            "sha256": digest,
            "expected_path": expected_path,
            "gpu_name": gpu_name,
            "loads": 0,
            "error": None,
            "backing": backing,
            "dispatch_data": dispatch_data,
            "device": device,
            "metal": metal,
            "objc": objc,
            "system": system,
            "data_message": data_message,
            "path_message": path_message,
            "original_message": original_message,
        }

        @library_message_type
        def replacement(self_pointer, command, file_string, error_pointer):
            try:
                encoded_path = path_message(file_string, utf8_selector)
                actual_path = (os.fsdecode(encoded_path)
                               if encoded_path is not None else "")
                if str(Path(actual_path).resolve()) != expected_path:
                    return original_message(
                        self_pointer, command, file_string, error_pointer)
                state["loads"] += 1
                if state["loads"] != 1:
                    state["error"] = "duplicate verified metallib load"
                    return None
                return data_message(
                    self_pointer, data_selector, dispatch_data, error_pointer)
            except BaseException:
                state["error"] = "verified metallib callback failed"
                return None

        state["callback"] = replacement
        previous = objc.class_replaceMethod(
            device_class, file_selector,
            ctypes.cast(replacement, ctypes.c_void_p), encoding)
        if previous:
            raise ValueError("pre-existing Metal file-library override")
    except (AttributeError, OSError, TypeError, ValueError) as error:
        raise RuntimeError("failed to install verified metallib guard") from error
    _METALLIB_GUARD_V1 = state


def _native_translation_state_v1() -> str:
    try:
        system = ctypes.CDLL(ctypes.util.find_library("System"))
        system.sysctlbyname.argtypes = [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p, ctypes.c_size_t]
        system.sysctlbyname.restype = ctypes.c_int
        value = ctypes.c_int(-1)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        result = system.sysctlbyname(
            b"sysctl.proc_translated", ctypes.byref(value), ctypes.byref(size),
            None, 0)
        if result != 0 or size.value != ctypes.sizeof(value) or value.value not in (0, 1):
            raise ValueError("invalid translation state")
    except (AttributeError, OSError, TypeError, ValueError) as error:
        raise RuntimeError("unable to establish native translation state") from error
    return str(value.value)


def _verified_gpu_name_v1() -> str:
    if _METALLIB_GUARD_V1 is None:
        raise RuntimeError("verified Metal device is unavailable")
    value = _METALLIB_GUARD_V1.get("gpu_name")
    if type(value) is not str or not value.startswith("Apple "):
        raise RuntimeError("verified Metal GPU identity mismatch")
    return value


def _verified_metallib_observation_v1() -> dict[str, object]:
    if (_METALLIB_GUARD_V1 is None or _METALLIB_GUARD_V1["error"] is not None or
            _METALLIB_GUARD_V1["loads"] != 1):
        raise RuntimeError("verified metallib bytes were not consumed exactly once")
    return {
        "sha256": _METALLIB_GUARD_V1["sha256"],
        "load_method": "MTLDevice.newLibraryWithData:error:",
        "loads": _METALLIB_GUARD_V1["loads"],
    }


def _load_trusted_mlx_core_v1():
    """Load MLX core through PathFinder once, then require the sealed module object."""
    global _TRUSTED_MLX_CORE_MODULE_V1, _TRUSTED_MLX_CORE_MEMBERS_V1
    expected_origin = _preflight_mlx_core_identity_v1()
    if _TRUSTED_MLX_CORE_MODULE_V1 is None:
        if "mlx" in sys.modules or "mlx.core" in sys.modules:
            raise RuntimeError("MLX core import identity mismatch")
        _install_verified_metallib_guard_v1(expected_origin.parent.parent)
        package_root = expected_origin.parent
        package = types.ModuleType("mlx")
        package_spec = importlib.machinery.ModuleSpec(
            "mlx", loader=None, is_package=True)
        package_spec.submodule_search_locations = [str(package_root)]
        package.__spec__ = package_spec
        package.__loader__ = None
        package.__package__ = "mlx"
        package.__path__ = [str(package_root)]
        sys.modules["mlx"] = package
        helper_names = []
        try:
            if _CAPTURED_MLX_RUNTIME_FILES_V1 is None:
                raise RuntimeError("MLX runtime bytes were not captured")
            for relative_name, _ in MLX_PYTHON_ASSET_SHA256_V1:
                helper_source = _CAPTURED_MLX_RUNTIME_FILES_V1[relative_name]
                helper_name = f"mlx.{Path(relative_name).stem}"
                helper = types.ModuleType(helper_name)
                helper.__package__ = "mlx"
                helper.__file__ = f"<verified-{relative_name}>"
                helper.__spec__ = importlib.machinery.ModuleSpec(
                    helper_name, loader=None)
                sys.modules[helper_name] = helper
                helper_names.append(helper_name)
                exec(compile(helper_source, helper.__file__, "exec"), helper.__dict__)
                setattr(package, Path(relative_name).stem, helper)
        except BaseException:
            for helper_name in helper_names:
                sys.modules.pop(helper_name, None)
            sys.modules.pop("mlx", None)
            raise
        loader = importlib.machinery.ExtensionFileLoader(
            "mlx.core", str(expected_origin))
        module_spec = importlib.util.spec_from_file_location(
            "mlx.core", expected_origin, loader=loader)
        if (module_spec is None or type(module_spec.loader) is not
                importlib.machinery.ExtensionFileLoader):
            raise RuntimeError("MLX core import identity mismatch")
        original_meta_path = sys.meta_path
        try:
            sys.meta_path = [
                importlib.machinery.BuiltinImporter,
                importlib.machinery.FrozenImporter,
            ]
            module = importlib.util.module_from_spec(module_spec)
            sys.modules["mlx.core"] = module
            loader.exec_module(module)
            setattr(package, "core", module)
        except BaseException:
            sys.modules.pop("mlx.core", None)
            for helper_name in helper_names:
                sys.modules.pop(helper_name, None)
            sys.modules.pop("mlx", None)
            raise
        finally:
            sys.meta_path = original_meta_path
    else:
        module = _TRUSTED_MLX_CORE_MODULE_V1
    module_file = getattr(module, "__file__", None)
    module_spec = getattr(module, "__spec__", None)
    if (sys.modules.get("mlx.core") is not module or
            module.__name__ != "mlx.core" or type(module_file) is not str or
            Path(module_file).resolve() != expected_origin or
            module_spec is None or module_spec.origin is None or
            Path(module_spec.origin).resolve() != expected_origin or
            type(module_spec.loader) is not
            importlib.machinery.ExtensionFileLoader or
            getattr(module, "__loader__", None) is not module_spec.loader):
        raise RuntimeError("MLX core import identity mismatch")
    if _TRUSTED_MLX_CORE_MEMBERS_V1 is None:
        try:
            _TRUSTED_MLX_CORE_MEMBERS_V1 = MappingProxyType({
                name: getattr(module, name) for name in MLX_REQUIRED_MEMBERS_V1
            })
        except AttributeError as exc:
            raise RuntimeError("MLX core import identity mismatch") from exc
    elif any(getattr(module, name, None) is not value
             for name, value in _TRUSTED_MLX_CORE_MEMBERS_V1.items()):
        raise RuntimeError("MLX core import identity mismatch")
    _TRUSTED_MLX_CORE_MODULE_V1 = module
    return module


def _loaded_macho_cdhash_sha256_v1(header: int, slide: int) -> str:
    """Hash the CodeDirectory bytes from one image already mapped by dyld."""
    try:
        fields = struct.unpack("<8I", ctypes.string_at(header, 32))
        if fields[0] != 0xFEEDFACF:
            raise ValueError("loaded image is not Mach-O 64")
        command_count, command_bytes = fields[4], fields[5]
        if command_count > 4096 or command_bytes > 16 * 1024 * 1024:
            raise ValueError("loaded image command table is unreasonable")
        offset = 32
        end = offset + command_bytes
        linkedit = None
        signature = None
        for _ in range(command_count):
            if offset + 8 > end:
                raise ValueError("truncated Mach-O load commands")
            command, size = struct.unpack(
                "<II", ctypes.string_at(header + offset, 8))
            if size < 8 or offset + size > end:
                raise ValueError("invalid Mach-O load command")
            payload = ctypes.string_at(header + offset, size)
            if command == 0x19 and size >= 72:
                values = struct.unpack("<II16sQQQQiiII", payload[:72])
                if values[2].rstrip(b"\0") == b"__LINKEDIT":
                    linkedit = (values[3], values[5])
            elif command == 0x1D and size >= 16:
                _, _, data_offset, data_size = struct.unpack("<IIII", payload[:16])
                signature = (data_offset, data_size)
            offset += size
        if linkedit is None or signature is None:
            raise ValueError("loaded image has no embedded signature")
        vmaddr, file_offset = linkedit
        data_offset, data_size = signature
        if data_size < 20 or data_size > 16 * 1024 * 1024:
            raise ValueError("invalid loaded signature size")
        address = slide + vmaddr - file_offset + data_offset
        blob = ctypes.string_at(address, data_size)
        magic, length, count = struct.unpack(">III", blob[:12])
        if magic != 0xFADE0CC0 or length < 12 or length > len(blob) or count > 64:
            raise ValueError("invalid loaded signature superblob")
        blob = blob[:length]
        code_directory = None
        for index in range(count):
            table_offset = 12 + 8 * index
            if table_offset + 8 > len(blob):
                raise ValueError("truncated loaded signature index")
            slot, blob_offset = struct.unpack(
                ">II", blob[table_offset:table_offset + 8])
            if blob_offset + 8 > len(blob):
                raise ValueError("invalid loaded signature blob offset")
            child_magic, child_length = struct.unpack(
                ">II", blob[blob_offset:blob_offset + 8])
            if child_length < 8 or blob_offset + child_length > len(blob):
                raise ValueError("invalid loaded signature blob")
            if slot == 0 and child_magic == 0xFADE0C02:
                code_directory = blob[blob_offset:blob_offset + child_length]
        if code_directory is None:
            raise ValueError("loaded image has no primary CodeDirectory")
        return hashlib.sha256(code_directory).hexdigest()
    except (OSError, OverflowError, struct.error, TypeError, ValueError) as error:
        raise RuntimeError("loaded MLX image identity mismatch") from error


def _loaded_mlx_native_images_v1(module) -> list[dict[str, str]]:
    """Attest pinned CodeDirectories from MLX images already mapped by dyld."""
    module_file = Path(module.__file__).resolve()
    package_root = module_file.parent
    expected_paths = {
        module_file: "mlx.core",
        (package_root / "lib/libmlx.dylib").resolve(): "libmlx.dylib",
        (package_root / "lib/libjaccl.dylib").resolve(): "libjaccl.dylib",
    }
    expected_hashes = dict(MLX_LOADED_IMAGE_CDHASH_SHA256_V1)
    system_path = ctypes.util.find_library("System")
    if not system_path:
        raise RuntimeError("loaded MLX image identity mismatch")
    dyld = ctypes.CDLL(system_path)
    dyld._dyld_image_count.restype = ctypes.c_uint32
    dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    dyld._dyld_get_image_name.restype = ctypes.c_char_p
    dyld._dyld_get_image_header.argtypes = [ctypes.c_uint32]
    dyld._dyld_get_image_header.restype = ctypes.c_void_p
    dyld._dyld_get_image_vmaddr_slide.argtypes = [ctypes.c_uint32]
    dyld._dyld_get_image_vmaddr_slide.restype = ctypes.c_longlong
    found: dict[str, str] = {}
    for index in range(dyld._dyld_image_count()):
        raw_path = dyld._dyld_get_image_name(index)
        if not raw_path:
            continue
        try:
            path = Path(os.fsdecode(raw_path)).resolve()
        except (OSError, UnicodeError):
            continue
        name = expected_paths.get(path)
        if name is None:
            continue
        if name in found:
            raise RuntimeError("loaded MLX image identity mismatch")
        header = dyld._dyld_get_image_header(index)
        slide = dyld._dyld_get_image_vmaddr_slide(index)
        digest = _loaded_macho_cdhash_sha256_v1(header, slide)
        if digest != expected_hashes[name]:
            raise RuntimeError("loaded MLX image identity mismatch")
        found[name] = digest
    if set(found) != set(expected_hashes):
        raise RuntimeError("loaded MLX image identity mismatch")
    return [{"name": name, "cdhash_sha256": found[name]}
            for name, _ in MLX_LOADED_IMAGE_CDHASH_SHA256_V1]


def probe_mlx_import_v1() -> dict[str, object]:
    """Import the exact MLX core module and return the gate observation."""
    module = _load_trusted_mlx_core_v1()
    return {"imported": True, "module": "mlx.core",
            "loaded_native_images": _loaded_mlx_native_images_v1(module),
            "metallib": _verified_metallib_observation_v1()}


def _assert_reviewed_manifest(
        golden: Path, reviewed_manifest_sha256: str) -> MappingProxyType:
    bundle = read_tensor_evidence_bundle_v1(golden)
    manifest = bundle["manifest-v1.json"]
    if (type(reviewed_manifest_sha256) is not str or
            hashlib.sha256(manifest).hexdigest() != reviewed_manifest_sha256):
        raise TensorEvidenceErrorV1("native Windows predecessor/trust mismatch")
    return bundle


def _source_module_name_v1(relative: str) -> str:
    if (not relative.startswith("src/relativity_kernel_dsl/") or
            not relative.endswith(".py")):
        raise TensorEvidenceErrorV1("invalid protected Python source path")
    module = relative.removeprefix("src/").removesuffix(".py").replace("/", ".")
    return module.removesuffix(".__init__")


def _capture_python_source_closure_v1(bundle: MappingProxyType):
    manifest = _strict_json(bundle["manifest-v1.json"])
    protected = manifest.get("protected_sources")
    if type(protected) is not list or not protected:
        raise TensorEvidenceErrorV1("missing reviewed protected source closure")
    repo_root = Path(__file__).resolve().parents[2]
    expected_harness = (
        repo_root / "src/relativity_kernel_dsl/tensor_mlx_native_v1.py").resolve()
    if Path(__file__).resolve() != expected_harness:
        raise TensorEvidenceErrorV1("native harness origin mismatch")
    modules = []
    rows = []
    seen_paths = set()
    for row in protected:
        if (type(row) is not dict or set(row) != {"path", "sha256"} or
                type(row["path"]) is not str or type(row["sha256"]) is not str or
                row["path"] in seen_paths):
            raise TensorEvidenceErrorV1("invalid reviewed protected source closure")
        path = (repo_root / row["path"]).resolve()
        try:
            path.relative_to(repo_root)
            payload = path.read_bytes()
        except (OSError, ValueError) as error:
            raise TensorEvidenceErrorV1(
                "reviewed protected source unavailable") from error
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise TensorEvidenceErrorV1("reviewed protected source identity mismatch")
        seen_paths.add(row["path"])
        rows.append({"path": row["path"], "sha256": row["sha256"],
                     "size": len(payload)})
        modules.append({"module": _source_module_name_v1(row["path"]),
                        "path": row["path"], "source": payload})
    harness_source = expected_harness.read_bytes()
    harness_relative = "src/relativity_kernel_dsl/tensor_mlx_native_v1.py"
    if harness_relative in seen_paths:
        raise TensorEvidenceErrorV1("native harness unexpectedly protected upstream")
    rows.append({"path": harness_relative,
                 "sha256": hashlib.sha256(harness_source).hexdigest(),
                 "size": len(harness_source)})
    modules.append({"module": "relativity_kernel_dsl.tensor_mlx_native_v1",
                    "path": harness_relative, "source": harness_source})
    bootstrap_source = _ISOLATED_WORKER_BOOTSTRAP_V1.encode("utf-8")
    rows.append({"path": "<isolated-bootstrap-v1>",
                 "sha256": hashlib.sha256(bootstrap_source).hexdigest(),
                 "size": len(bootstrap_source)})
    rows.sort(key=lambda row: row["path"])
    closure_document = {
        "schema": "relativity.tensor-mac-python-source-closure/v1",
        "sources": rows,
    }
    closure_bytes = canonical_json_bytes_v1(closure_document)
    closure_sha256 = hashlib.sha256(closure_bytes).hexdigest()
    return (tuple((row["path"], row["sha256"], row["size"]) for row in rows),
            tuple(modules), closure_sha256)


def _run_isolated_tensor_mlx_mac_bundle_v1(
        bundle: MappingProxyType,
        reviewed_manifest_sha256: str) -> TensorMLXMacRunV1:
    source_closure, modules, closure_sha256 = _capture_python_source_closure_v1(bundle)
    _, _, runtime_closure, runtime_files, runtime_sha256 = (
        _capture_mlx_runtime_closure_v1())
    with tempfile.TemporaryDirectory(prefix="tensor-mlx-runtime-") as directory:
        private_root = Path(directory)
        private_home = private_root / "home"
        private_tmp = private_root / "tmp"
        private_home.mkdir(mode=0o700)
        private_tmp.mkdir(mode=0o700)
        environment = {
            "HOME": str(private_home),
            "TMPDIR": str(private_tmp),
            "PATH": "/usr/bin:/bin",
            "LANG": "C",
            "LC_ALL": "C",
        }
        runtime_root = private_root / "site-packages"
        for relative, payload in runtime_files:
            target = (runtime_root / relative).resolve()
            target.relative_to(runtime_root.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            target.chmod(0o444)
        request = {
            "reviewed_manifest_sha256": reviewed_manifest_sha256,
            "source_closure_sha256": closure_sha256,
            "source_closure": [
                {"path": path, "sha256": digest, "size": size}
                for path, digest, size in source_closure],
            "runtime_root": str(runtime_root.resolve()),
            "runtime_closure_sha256": runtime_sha256,
            "runtime_closure": [
                {"path": path, "sha256": digest, "size": size}
                for path, digest, size in runtime_closure],
            "modules": [
                {"module": row["module"], "path": row["path"],
                 "source_b64": base64.b64encode(row["source"]).decode("ascii")}
                for row in modules],
            "windows_bundle": [
                {"path": path,
                 "payload_b64": base64.b64encode(bundle[path]).decode("ascii")}
                for path in REQUIRED_RELATIVE_PATHS_V1],
        }
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _ISOLATED_WORKER_BOOTSTRAP_V1],
            input=canonical_json_bytes_v1(request), capture_output=True,
            env=environment, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"isolated MLX worker failed: {detail}")
    response = _strict_json(result.stdout)
    if (type(response) is not dict or set(response) != {
            "packets", "tool", "harness_sha256", "environment",
            "source_closure", "runtime_closure"} or
            response["harness_sha256"] != closure_sha256 or
            response["source_closure"] != [list(row) for row in source_closure] or
            response["runtime_closure"] != [list(row) for row in runtime_closure] or
            type(response["packets"]) is not list or
            len(response["packets"]) != len(MAC_GATES_V1) or
            type(response["environment"]) is not list or
            any(type(row) is not list or len(row) != 2 or
                any(type(item) is not str for item in row)
                for row in response["environment"])):
        raise TensorEvidenceErrorV1("invalid isolated MLX worker response")
    try:
        packets = tuple(base64.b64decode(item, validate=True)
                        for item in response["packets"])
    except (TypeError, ValueError) as error:
        raise TensorEvidenceErrorV1("invalid isolated MLX packet encoding") from error
    manifest = _strict_json(bundle["manifest-v1.json"])
    caller_trust = TensorEvidenceTrustV1(
        reviewed_manifest_sha256,
        tuple(TensorArtifactTrustV1(path, media)
              for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)),
        tuple(TensorProtectedSourceTrustV1(row["path"], row["sha256"])
              for row in manifest["protected_sources"]),
    )
    mac_trust = MacTensorEvidenceTrustV1(
        response["tool"], response["harness_sha256"],
        tuple((row[0], row[1]) for row in response["environment"]))
    run = TensorMLXMacRunV1(
        packets, caller_trust, mac_trust, bundle, source_closure, runtime_closure)
    for index, packet in enumerate(packets):
        validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": packet,
                              "predecessor_packets": packets[:index]}),
            caller_trust, bundle, mac_trust)
    return run


def _trusted_bytes(bundle: MappingProxyType, relative: str) -> bytes:
    manifest = json.loads(bundle["manifest-v1.json"])
    matches = [row for row in manifest["artifacts"] if row["path"] == relative]
    if len(matches) != 1:
        raise RuntimeError(f"missing trusted TensorIR artifact: {relative}")
    payload = bundle[relative]
    row = matches[0]
    if row["size"] != len(payload) or row["sha256"] != hashlib.sha256(payload).hexdigest():
        raise RuntimeError(f"TensorIR artifact trust mismatch: {relative}")
    return payload


def _native_program(bundle: MappingProxyType):
    mx = _load_trusted_mlx_core_v1()
    program = json.loads(_trusted_bytes(bundle, "mlx/program-v1.json"))
    fixture = json.loads(_trusted_bytes(bundle, "fixtures/inputs-constants-v1.json"))
    rows = {row["id"]: row for row in fixture["inputs"]}
    for row in fixture["constants"]:
        rows[row["id"]["value"]] = {
            "shape": [item["value"] for item in row["shape"]],
            "data_le_hex": row["data_le_hex"],
        }

    def array(row):
        values = [item[0] for item in struct.iter_unpack(
            "<f", bytes.fromhex(row["data_le_hex"]))]
        return mx.array(values, dtype=mx.float32).reshape(row["shape"])

    arguments = tuple(array(rows[row["value_id"]]) for row in program["arguments"])
    source = _trusted_bytes(bundle, "mlx/lowered-v1.py")
    namespace: dict[str, object] = {}
    exec(compile(source, "tensor-ir-v1/mlx/lowered-v1.py", "exec"), namespace)
    function = namespace.get("tensor_program")
    if not callable(function):
        raise RuntimeError("trusted MLX source did not define tensor_program")
    return mx, function, arguments, program


def _probe_mlx_first_compile_from_bundle_v1(
        bundle: MappingProxyType) -> dict[str, object]:
    mx, function, arguments, program = _native_program(bundle)
    compiled = mx.compile(function, shapeless=False)
    outputs = compiled(*arguments)
    if type(outputs) is not tuple or len(outputs) != len(program["outputs"]):
        raise RuntimeError("compiled MLX output closure mismatch")
    mx.eval(*outputs)
    return {"api": "mx.compile", "invocation": "first", "shapeless": False,
            "compiled": True}


def probe_mlx_first_compile_v1(
        golden: Path, reviewed_manifest_sha256: str) -> dict[str, object]:
    """Compile and invoke one immutable reviewed TensorIR packet snapshot."""
    bundle = _assert_reviewed_manifest(Path(golden), reviewed_manifest_sha256)
    return _probe_mlx_first_compile_from_bundle_v1(bundle)


def _probe_mlx_eval_export_from_bundle_v1(
        bundle: MappingProxyType) -> dict[str, object]:
    mx, _, arguments, program = _native_program(bundle)
    expected = json.loads(_trusted_bytes(bundle, "transformer/complete-v1.json"))[
        "checkpoints"]
    argument_ids = [row["value_id"] for row in program["arguments"]]
    checkpoint_ids = [row["id"] for row in expected[len(argument_ids):]]
    targets = {row["origin_value_id"]: row["target"]
               for row in program["statements"] if row["generated"] is False}
    if any(identifier not in targets for identifier in checkpoint_ids):
        raise RuntimeError("native checkpoint target closure mismatch")
    tree = ast.parse(_trusted_bytes(bundle, "mlx/lowered-v1.py"), mode="exec")
    function_node = tree.body[1]
    if not isinstance(function_node, ast.FunctionDef) or not isinstance(
            function_node.body[-1], ast.Return):
        raise RuntimeError("trusted MLX source function shape mismatch")
    function_node.body[-1].value = ast.Tuple(
        elts=[ast.Name(id=targets[identifier], ctx=ast.Load())
              for identifier in checkpoint_ids], ctx=ast.Load())
    ast.fix_missing_locations(tree)
    namespace: dict[str, object] = {}
    exec(compile(tree, "tensor-ir-v1/mlx/lowered-v1-instrumented.py", "exec"), namespace)
    function = namespace["tensor_program"]
    compiled = mx.compile(function, shapeless=False)
    outputs = compiled(*arguments)
    if type(outputs) is not tuple or len(outputs) != len(checkpoint_ids):
        raise RuntimeError("compiled MLX output closure mismatch")
    mx.eval(*arguments, *outputs)
    identifiers = argument_ids + checkpoint_ids
    arrays = (*arguments, *outputs)
    if identifiers != [row["id"] for row in expected] or len(arrays) != len(expected):
        raise RuntimeError("native checkpoint order mismatch")
    checkpoints = []
    for identifier, array, reference in zip(identifiers, arrays, expected):
        payload = bytes(array)
        shape = list(array.shape)
        if shape != reference["shape"]:
            raise RuntimeError(f"native checkpoint shape mismatch: {identifier}")
        checkpoints.append({"id": identifier, "shape": shape,
                            "data_le_hex": payload.hex(),
                            "sha256": hashlib.sha256(payload).hexdigest()})
    return {"api": "mx.eval", "host_copy": "owned-bytes",
            "checkpoints": checkpoints}


def probe_mlx_eval_export_v1(
        golden: Path, reviewed_manifest_sha256: str) -> dict[str, object]:
    """Evaluate all checkpoints from one immutable reviewed packet snapshot."""
    bundle = _assert_reviewed_manifest(Path(golden), reviewed_manifest_sha256)
    return _probe_mlx_eval_export_from_bundle_v1(bundle)


def _parity_observation(bundle: MappingProxyType, observed: object) -> dict[str, object]:
    reference = json.loads(_trusted_bytes(bundle, "transformer/complete-v1.json"))[
        "checkpoints"]
    if type(observed) is not list or len(observed) != len(reference):
        raise RuntimeError("native parity checkpoint closure mismatch")
    checkpoints = []
    for actual_row, reference_row in zip(observed, reference):
        actual = tuple(item[0] for item in struct.iter_unpack(
            "<f", bytes.fromhex(actual_row["data_le_hex"])))
        expected = tuple(item[0] for item in struct.iter_unpack(
            "<f", bytes.fromhex(reference_row["data_le_hex"])))
        if len(actual) != len(expected) or not all(map(math.isfinite, (*actual, *expected))):
            raise RuntimeError(f"nonfinite or incomplete native checkpoint: {actual_row['id']}")
        errors = tuple(abs(value - wanted) for value, wanted in zip(actual, expected))
        failures = tuple(index for index, (error, wanted) in enumerate(zip(errors, expected))
                         if error > 1e-5 + 1e-4 * abs(wanted))
        relative = tuple(error / abs(wanted) if wanted else
                         (0.0 if error == 0.0 else 1.0e300)
                         for error, wanted in zip(errors, expected))
        checkpoints.append({
            "id": reference_row["id"], "shape": reference_row["shape"],
            "reference_le_hex": reference_row["data_le_hex"],
            "observed_le_hex": actual_row["data_le_hex"],
            "max_abs": float(max(errors, default=0.0)),
            "max_rel": float(max(relative, default=0.0)),
            "first_failure": failures[0] if failures else None,
        })
    return {"formula": "abs<=1e-5+1e-4*abs(reference)",
            "checkpoints": checkpoints}


def probe_mlx_stdlib_parity_v1(
        golden: Path, reviewed_manifest_sha256: str) -> dict[str, object]:
    """Compare the owned native export with every frozen stdlib checkpoint."""
    bundle = _assert_reviewed_manifest(Path(golden), reviewed_manifest_sha256)
    observed = _probe_mlx_eval_export_from_bundle_v1(bundle)["checkpoints"]
    return _parity_observation(bundle, observed)


def _strict_json(data: bytes):
    def pairs(items):
        result = {}
        for key, value in items:
            if type(key) is not str or key in result:
                raise TensorEvidenceErrorV1("invalid or duplicate native packet key")
            result[key] = value
        return result
    try:
        value = json.loads(data, object_pairs_hook=pairs,
                           parse_constant=lambda token: (_ for _ in ()).throw(
                               ValueError(token)))
    except (UnicodeError, ValueError, TypeError) as error:
        raise TensorEvidenceErrorV1("invalid canonical native packet JSON") from error
    if canonical_json_bytes_v1(value) != data:
        raise TensorEvidenceErrorV1("noncanonical native packet JSON")
    return value


def validate_native_mac_tensor_packet_v1(
        packet, caller_trust=None, windows_bundle=None, mac_trust=None):
    """Validate native-byte Mac packets without changing the frozen Windows validator."""
    if (type(packet) is not MappingProxyType or
            tuple(packet) != ("packet", "predecessor_packets") or
            type(packet["packet"]) is not bytes or
            type(packet["predecessor_packets"]) is not tuple):
        raise TensorEvidenceErrorV1("invalid native Mac packet")
    if (type(caller_trust) is not TensorEvidenceTrustV1 or
            type(windows_bundle) is not MappingProxyType or
            type(mac_trust) is not MacTensorEvidenceTrustV1):
        raise TypeError("native Mac validation requires exact trust and Windows bytes")
    if (tuple(windows_bundle) != REQUIRED_RELATIVE_PATHS_V1 or
            hashlib.sha256(windows_bundle["manifest-v1.json"]).hexdigest() !=
            caller_trust.manifest_sha256):
        raise TensorEvidenceErrorV1("native Windows predecessor/trust mismatch")
    manifest = _strict_json(windows_bundle["manifest-v1.json"])
    expected_artifacts = [
        {"path": path, "media_type": media,
         "sha256": hashlib.sha256(windows_bundle[path]).hexdigest(),
         "size": len(windows_bundle[path])}
        for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)]
    expected_protected = tuple(
        TensorProtectedSourceTrustV1(row["path"], row["sha256"])
        for row in manifest.get("protected_sources", ()))
    if (manifest.get("artifacts") != expected_artifacts or
            caller_trust.artifacts != tuple(
                TensorArtifactTrustV1(path, media)
                for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)) or
            caller_trust.protected_sources != expected_protected or
            any(type(row) is not TensorProtectedSourceTrustV1
                for row in caller_trust.protected_sources)):
        raise TensorEvidenceErrorV1("native Windows artifact binding mismatch")
    value = _strict_json(packet["packet"])
    if type(value) is not dict or value.get("gate") not in MAC_GATES_V1:
        raise TensorEvidenceErrorV1("invalid native Mac gate")
    index = MAC_GATES_V1.index(value["gate"])
    predecessors = packet["predecessor_packets"]
    if (len(predecessors) != index or
            any(type(item) is not bytes for item in predecessors)):
        raise TensorEvidenceErrorV1("invalid native Mac predecessor chain")
    for prior_index, prior in enumerate(predecessors):
        validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": prior,
                              "predecessor_packets": predecessors[:prior_index]}),
            caller_trust, windows_bundle, mac_trust)
    predecessor = ("PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN" if index == 0
                   else MAC_GATES_V1[index - 1])
    predecessor_bytes = (windows_bundle["manifest-v1.json"] if index == 0
                         else predecessors[-1])
    windows_sha = hashlib.sha256(b"".join(
        path.encode("ascii") + b"\0" + windows_bundle[path]
        for path in REQUIRED_RELATIVE_PATHS_V1)).hexdigest()
    environment = dict(mac_trust.environment)
    common = {"schema", "gate", "predecessor", "status", "claim_satisfied",
              "predecessor_packet_sha256", "windows_packet_sha256",
              "caller_trust_manifest_sha256", "tool", "harness_sha256",
              "environment", "observations", "errors"}
    if (set(value) != common or
            value.get("schema") != "relativity.tensor-mac-gate/v1" or
            value.get("predecessor") != predecessor or
            value.get("status") != "PASS" or value.get("claim_satisfied") is not True or
            value.get("predecessor_packet_sha256") != hashlib.sha256(
                predecessor_bytes).hexdigest() or
            value.get("windows_packet_sha256") != windows_sha or
            value.get("caller_trust_manifest_sha256") != caller_trust.manifest_sha256 or
            value.get("tool") != mac_trust.tool or
            value.get("harness_sha256") != mac_trust.harness_sha256 or
            value.get("environment") != environment or len(environment) != 10 or
            set(environment) != {"mlx_version", "python_version", "macos_version", "device",
                                 "platform_system", "machine", "translated", "gpu_name",
                                 "execution_mode", "runtime_closure_sha256"} or
            any(type(item) is not str or not item for item in environment.values()) or
            environment["mlx_version"] != MLX_DISTRIBUTION_VERSION_V1 or
            environment["platform_system"] != "Darwin" or
            environment["machine"] != "arm64" or
            environment["translated"] != "0" or
            not environment["gpu_name"].startswith("Apple ") or
            environment["device"] != "Device(gpu, 0)" or
            environment["execution_mode"] != "isolated-python-I-S" or
            len(environment["runtime_closure_sha256"]) != 64 or
            any(character not in "0123456789abcdef"
                for character in environment["runtime_closure_sha256"]) or
            value.get("errors") != []):
        raise TensorEvidenceErrorV1("native Mac trust/environment mismatch")
    observations = value.get("observations")
    if type(observations) is not dict:
        raise TensorEvidenceErrorV1("native Mac observations missing")
    if value["gate"] == "PASS_MLX_IMPORT":
        expected_images = [
            {"name": name, "cdhash_sha256": digest}
            for name, digest in MLX_LOADED_IMAGE_CDHASH_SHA256_V1]
        expected_metallib = {
            "sha256": dict(MLX_NATIVE_ASSET_SHA256_V1)["mlx/lib/mlx.metallib"],
            "load_method": "MTLDevice.newLibraryWithData:error:",
            "loads": 1,
        }
        valid = (set(observations) == {
                    "imported", "module", "loaded_native_images", "metallib"} and
                 observations["imported"] is True and
                 observations["module"] == "mlx.core" and
                 observations["loaded_native_images"] == expected_images and
                 type(observations["metallib"]) is dict and
                 set(observations["metallib"]) == set(expected_metallib) and
                 type(observations["metallib"]["loads"]) is int and
                 observations["metallib"]["loads"] == 1 and
                 observations["metallib"] == expected_metallib)
    elif value["gate"] == "PASS_MLX_FIRST_COMPILE":
        valid = (set(observations) == {"api", "invocation", "shapeless", "compiled"} and
                 observations["api"] == "mx.compile" and
                 observations["invocation"] == "first" and
                 observations["shapeless"] is False and
                 observations["compiled"] is True)
    elif value["gate"] == "PASS_MLX_EVAL_EXPORT":
        reference = _strict_json(windows_bundle["transformer/complete-v1.json"])[
            "checkpoints"]
        rows = observations.get("checkpoints")
        valid = (set(observations) == {"api", "host_copy", "checkpoints"} and
                 observations.get("api") == "mx.eval" and
                 observations.get("host_copy") == "owned-bytes" and
                 type(rows) is list and len(rows) == len(reference))
        if valid and type(rows) is list:
            for row, wanted in zip(rows, reference):
                try:
                    payload = bytes.fromhex(row["data_le_hex"])
                    elements = math.prod(wanted["shape"])
                except Exception:
                    valid = False
                    break
                if (set(row) != {"id", "shape", "data_le_hex", "sha256"} or
                        row["id"] != wanted["id"] or
                        type(row["shape"]) is not list or
                        any(type(dimension) is not int for dimension in row["shape"]) or
                        row["shape"] != wanted["shape"] or
                        row["data_le_hex"] != payload.hex() or len(payload) != 4 * elements or
                        row["sha256"] != hashlib.sha256(payload).hexdigest()):
                    valid = False
                    break
    elif value["gate"] == "PASS_MLX_STDLIB_PARITY":
        reference = _strict_json(windows_bundle["transformer/complete-v1.json"])[
            "checkpoints"]
        eval_rows = _strict_json(predecessors[-1])["observations"]["checkpoints"]
        rows = observations.get("checkpoints")
        valid = (set(observations) == {"formula", "checkpoints"} and
                 observations.get("formula") == "abs<=1e-5+1e-4*abs(reference)" and
                 type(rows) is list and len(rows) == len(reference))
        if valid and type(rows) is list:
            for row, wanted, exported in zip(rows, reference, eval_rows):
                try:
                    actual_values = tuple(item[0] for item in struct.iter_unpack(
                        "<f", bytes.fromhex(row["observed_le_hex"])))
                    wanted_values = tuple(item[0] for item in struct.iter_unpack(
                        "<f", bytes.fromhex(row["reference_le_hex"])))
                except Exception:
                    valid = False
                    break
                errors = tuple(abs(actual - expected)
                               for actual, expected in zip(actual_values, wanted_values))
                failures = tuple(position for position, (error, expected) in enumerate(
                    zip(errors, wanted_values)) if error > 1e-5 + 1e-4 * abs(expected))
                relative = tuple(error / abs(expected) if expected else
                                 (0.0 if error == 0.0 else 1.0e300)
                                 for error, expected in zip(errors, wanted_values))
                if (set(row) != {"id", "shape", "reference_le_hex", "observed_le_hex",
                                 "max_abs", "max_rel", "first_failure"} or
                        row["id"] != wanted["id"] or
                        type(row["shape"]) is not list or
                        any(type(dimension) is not int for dimension in row["shape"]) or
                        row["shape"] != wanted["shape"] or
                        row["reference_le_hex"] != wanted["data_le_hex"] or
                        row["observed_le_hex"] != exported["data_le_hex"] or
                        type(row["max_abs"]) is not float or
                        type(row["max_rel"]) is not float or
                        len(actual_values) != len(wanted_values) or
                        not all(map(math.isfinite, (*actual_values, *wanted_values))) or
                        row["max_abs"] != max(errors, default=0.0) or
                        row["max_rel"] != max(relative, default=0.0) or
                        row["first_failure"] != (failures[0] if failures else None) or
                        failures):
                    valid = False
                    break
    else:
        expected_images = [
            {"name": name, "cdhash_sha256": digest}
            for name, digest in MLX_LOADED_IMAGE_CDHASH_SHA256_V1]
        expected_metallib = {
            "sha256": dict(MLX_NATIVE_ASSET_SHA256_V1)["mlx/lib/mlx.metallib"],
            "load_method": "MTLDevice.newLibraryWithData:error:",
            "loads": 1,
        }
        valid = (set(observations) == {
            "final_bridge", "all_prior_gates_complete", "windows_predecessor",
            "loaded_native_images", "metallib"} and
            observations["final_bridge"] is True and
            observations["all_prior_gates_complete"] is True and
            observations["windows_predecessor"] ==
            "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN" and
            observations["loaded_native_images"] == expected_images and
            type(observations["metallib"]) is dict and
            set(observations["metallib"]) == set(expected_metallib) and
            type(observations["metallib"]["loads"]) is int and
            observations["metallib"]["loads"] == 1 and
            observations["metallib"] == expected_metallib)
    if not valid:
        raise TensorEvidenceErrorV1("invalid native Mac gate observation")
    return True


def _measure_mac_trust_v1() -> MacTensorEvidenceTrustV1:
    if (type(_EXECUTED_SOURCE_CLOSURE_SHA256_V1) is not str or
            len(_EXECUTED_SOURCE_CLOSURE_SHA256_V1) != 64 or
            type(_EXECUTED_RUNTIME_CLOSURE_SHA256_V1) is not str or
            len(_EXECUTED_RUNTIME_CLOSURE_SHA256_V1) != 64):
        raise RuntimeError("native execution requires isolated source/runtime closure")
    mx = _load_trusted_mlx_core_v1()
    environment = {
        "mlx_version": MLX_DISTRIBUTION_VERSION_V1,
        "python_version": platform.python_version(),
        "macos_version": platform.mac_ver()[0],
        "platform_system": platform.system(),
        "machine": platform.machine(),
        "translated": _native_translation_state_v1(),
        "gpu_name": _verified_gpu_name_v1(),
        "device": str(mx.default_device()),
        "execution_mode": "isolated-python-I-S",
        "runtime_closure_sha256": _EXECUTED_RUNTIME_CLOSURE_SHA256_V1,
    }
    return MacTensorEvidenceTrustV1(
        "tensor-mlx-native-v1", _EXECUTED_SOURCE_CLOSURE_SHA256_V1,
        tuple(sorted(environment.items())))


def _run_tensor_mlx_mac_bundle_v1(
        bundle: MappingProxyType,
        reviewed_manifest_sha256: str) -> TensorMLXMacRunV1:
    if (type(_EXECUTED_SOURCE_CLOSURE_ROWS_V1) is not tuple or
            not _EXECUTED_SOURCE_CLOSURE_ROWS_V1 or
            type(_EXECUTED_RUNTIME_CLOSURE_ROWS_V1) is not tuple or
            not _EXECUTED_RUNTIME_CLOSURE_ROWS_V1):
        raise RuntimeError("native execution requires isolated source/runtime closure")
    manifest = _strict_json(bundle["manifest-v1.json"])
    caller_trust = TensorEvidenceTrustV1(
        reviewed_manifest_sha256,
        tuple(TensorArtifactTrustV1(path, media)
              for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)),
        tuple(TensorProtectedSourceTrustV1(row["path"], row["sha256"])
              for row in manifest["protected_sources"]),
    )
    import_observation = probe_mlx_import_v1()
    mac_trust = _measure_mac_trust_v1()
    environment = dict(mac_trust.environment)
    harness_sha256 = mac_trust.harness_sha256
    compile_observation = _probe_mlx_first_compile_from_bundle_v1(bundle)
    eval_observation = _probe_mlx_eval_export_from_bundle_v1(bundle)
    parity_observation = _parity_observation(
        bundle, eval_observation["checkpoints"])
    final_module = _load_trusted_mlx_core_v1()
    final_observation = {
        "final_bridge": True,
        "all_prior_gates_complete": True,
        "windows_predecessor": "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN",
        "loaded_native_images": _loaded_mlx_native_images_v1(final_module),
        "metallib": _verified_metallib_observation_v1(),
    }
    observations = (
        import_observation,
        compile_observation,
        eval_observation,
        parity_observation,
        final_observation,
    )
    windows_sha = hashlib.sha256(b"".join(
        path.encode("ascii") + b"\0" + bundle[path]
        for path in REQUIRED_RELATIVE_PATHS_V1)).hexdigest()
    packets: list[bytes] = []
    predecessor_name = "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN"
    predecessor_bytes = bundle["manifest-v1.json"]
    for gate, observation in zip(MAC_GATES_V1, observations):
        packet = canonical_json_bytes_v1({
            "schema": "relativity.tensor-mac-gate/v1", "gate": gate,
            "predecessor": predecessor_name, "status": "PASS",
            "claim_satisfied": True,
            "predecessor_packet_sha256": hashlib.sha256(predecessor_bytes).hexdigest(),
            "windows_packet_sha256": windows_sha,
            "caller_trust_manifest_sha256": reviewed_manifest_sha256,
            "tool": mac_trust.tool, "harness_sha256": harness_sha256,
            "environment": environment, "observations": observation, "errors": [],
        })
        validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": packet,
                              "predecessor_packets": tuple(packets)}),
            caller_trust, bundle, mac_trust)
        packets.append(packet)
        predecessor_name = gate
        predecessor_bytes = packet
    return TensorMLXMacRunV1(
        tuple(packets), caller_trust, mac_trust, bundle,
        _EXECUTED_SOURCE_CLOSURE_ROWS_V1, _EXECUTED_RUNTIME_CLOSURE_ROWS_V1)


def run_tensor_mlx_mac_continuation_v1(
        golden: Path, reviewed_manifest_sha256: str) -> TensorMLXMacRunV1:
    """Run all native gates in a fresh isolated interpreter over captured bytes."""
    bundle = _assert_reviewed_manifest(Path(golden), reviewed_manifest_sha256)
    return _run_isolated_tensor_mlx_mac_bundle_v1(
        bundle, reviewed_manifest_sha256)


def write_tensor_mlx_mac_evidence_v1(
        run: TensorMLXMacRunV1, target: Path,
        reviewed_manifest_sha256: str) -> Path:
    """Atomically publish a separate measured Mac candidate without touching goldens."""
    if type(run) is not TensorMLXMacRunV1:
        raise TypeError("run must be exact TensorMLXMacRunV1")
    if (type(run.packets) is not tuple or len(run.packets) != len(MAC_GATES_V1) or
            type(run.windows_bundle) is not MappingProxyType):
        raise TensorEvidenceErrorV1("publication requires a complete validated run")
    if (type(reviewed_manifest_sha256) is not str or
            run.caller_trust.manifest_sha256 != reviewed_manifest_sha256 or
            hashlib.sha256(run.windows_bundle["manifest-v1.json"]).hexdigest() !=
            reviewed_manifest_sha256):
        raise TensorEvidenceErrorV1(
            "publication requires external Windows trust")
    live_run = _run_isolated_tensor_mlx_mac_bundle_v1(
        run.windows_bundle, reviewed_manifest_sha256)
    if (run.packets != live_run.packets or
            run.caller_trust != live_run.caller_trust or
            run.mac_trust != live_run.mac_trust or
            run.source_closure != live_run.source_closure or
            run.runtime_closure != live_run.runtime_closure):
        raise TensorEvidenceErrorV1(
            "publication run differs from live execution")
    for index, packet in enumerate(run.packets):
        validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": packet,
                              "predecessor_packets": run.packets[:index]}),
            run.caller_trust, run.windows_bundle, run.mac_trust)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        gates = temporary / "gates"
        gates.mkdir()
        artifacts = []
        for gate, packet in zip(MAC_GATES_V1, run.packets):
            relative = f"gates/{gate.lower()}-v1.json"
            (temporary / relative).write_bytes(packet)
            artifacts.append({"path": relative, "sha256": hashlib.sha256(packet).hexdigest(),
                              "size": len(packet)})
        manifest = canonical_json_bytes_v1({
            "schema": "relativity.tensor-mac-native-evidence-manifest/v1",
            "status": "MEASURED_AWAITING_INDEPENDENT_REVIEW",
            "final_gate": MAC_GATES_V1[-1],
            "windows_manifest_sha256": run.caller_trust.manifest_sha256,
            "tool": run.mac_trust.tool,
            "harness_sha256": run.mac_trust.harness_sha256,
            "source_closure": [
                {"path": path, "sha256": digest, "size": size}
                for path, digest, size in run.source_closure],
            "runtime_closure": [
                {"path": path, "sha256": digest, "size": size}
                for path, digest, size in run.runtime_closure],
            "environment": dict(run.mac_trust.environment),
            "artifacts": artifacts,
            "nonclaims": {
                "independent_review": False,
                "model_runtime_mlx_executable": False,
                "native_memory_observed": False,
                "native_msl_validated": False,
                "performance": False,
            },
        })
        (temporary / "manifest-v1.json").write_bytes(manifest)
        temporary.replace(target)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target / "manifest-v1.json"


__all__ = ("TensorMLXMacRunV1", "probe_mlx_eval_export_v1",
           "probe_mlx_first_compile_v1", "probe_mlx_import_v1",
           "probe_mlx_stdlib_parity_v1", "run_tensor_mlx_mac_continuation_v1",
           "validate_native_mac_tensor_packet_v1",
           "write_tensor_mlx_mac_evidence_v1")
