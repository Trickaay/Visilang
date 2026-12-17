"""Native Apple/MLX continuation gates for the frozen TensorIR-v1 packet."""
from __future__ import annotations

import base64
import importlib.metadata
import platform
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest

if platform.system() != "Darwin" or platform.machine() != "arm64":
    pytest.skip("native MLX evidence requires Apple Silicon macOS", allow_module_level=True)
try:
    importlib.metadata.distribution("mlx")
except importlib.metadata.PackageNotFoundError:
    pytest.skip("native MLX evidence requires MLX", allow_module_level=True)

import relativity_kernel_dsl.tensor_mlx_native_v1 as native_mlx
from relativity_kernel_dsl.tensor_mlx_native_v1 import (
    probe_mlx_eval_export_v1,
    probe_mlx_first_compile_v1,
    probe_mlx_import_v1,
    probe_mlx_stdlib_parity_v1,
    run_tensor_mlx_mac_continuation_v1,
    validate_native_mac_tensor_packet_v1,
    write_tensor_mlx_mac_evidence_v1,
)
from relativity_kernel_dsl.tensor_evidence_v1 import (
    MAC_GATES_V1, TensorEvidenceErrorV1, canonical_json_bytes_v1,
    read_tensor_evidence_bundle_v1,
)
from types import MappingProxyType

GOLDEN = Path(__file__).resolve().parent / "golden/tensor-ir-v1"
REVIEWED_MANIFEST_SHA256 = "82e2921b111570fa0cad8072dc8837c727c0017e149ab0978b2c2ab536ed4bd7"


def test_gate1_import_observation_is_exact_and_native():
    observation = probe_mlx_import_v1()
    assert observation["imported"] is True
    assert observation["module"] == "mlx.core"
    assert observation["loaded_native_images"] == [
        {"name": "mlx.core",
         "cdhash_sha256": "02e05d6b9299b16505f53a03fe2e9a74aca21b092d981d40585680af8e7cdfc2"},
        {"name": "libmlx.dylib",
         "cdhash_sha256": "d01dafc31f4ce1dea8bea0fc91eacc109ff6168d71a9706a78d591adac98a8d5"},
        {"name": "libjaccl.dylib",
         "cdhash_sha256": "dfb117fb425bdfaabe3a0b01b0b3f226dedaf7f6bf8f0e989caeaf21efc2cacb"},
    ]
    assert observation["metallib"] == {
        "sha256": "dc59d1cceb1a5c7e578232e6e41e28e2c73c9463ac6dbc3886c3ee17ffc270ed",
        "load_method": "MTLDevice.newLibraryWithData:error:",
        "loads": 1,
    }


def test_native_run_packet_binds_apple_silicon_gpu_environment():
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    environment = json.loads(run.packets[0])["environment"]

    assert environment["platform_system"] == "Darwin"
    assert environment["machine"] == "arm64"
    assert environment["translated"] == "0"
    assert environment["gpu_name"].startswith("Apple ")
    assert environment["device"] == "Device(gpu, 0)"
    assert environment["execution_mode"] == "isolated-python-I-S"


def test_isolated_worker_does_not_inherit_home_or_tmpdir(monkeypatch):
    inherited = "/tmp/attacker-controlled-mlx-state"
    observed = {}
    original_run = native_mlx.subprocess.run

    def capture_run(*args, **kwargs):
        observed.update(kwargs["env"])
        return original_run(*args, **kwargs)

    monkeypatch.setenv("HOME", inherited)
    monkeypatch.setenv("TMPDIR", inherited)
    monkeypatch.setattr(native_mlx.subprocess, "run", capture_run)

    run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)

    assert observed["HOME"] != inherited
    assert observed["TMPDIR"] != inherited
    assert observed["HOME"] != observed["TMPDIR"]


def test_native_run_binds_the_exact_executed_python_source_closure():
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    rows = [{"path": path, "sha256": digest, "size": size}
            for path, digest, size in run.source_closure]
    by_path = {row["path"]: row for row in rows}
    windows_manifest = json.loads((GOLDEN / "manifest-v1.json").read_bytes())

    for protected in windows_manifest["protected_sources"]:
        assert by_path[protected["path"]]["sha256"] == protected["sha256"]
    assert "src/relativity_kernel_dsl/tensor_mlx_native_v1.py" in by_path
    assert "<isolated-bootstrap-v1>" in by_path
    closure_bytes = canonical_json_bytes_v1({
        "schema": "relativity.tensor-mac-python-source-closure/v1",
        "sources": rows,
    })
    assert run.mac_trust.harness_sha256 == hashlib.sha256(closure_bytes).hexdigest()


def test_native_run_binds_the_private_runtime_snapshot_used_by_mlx():
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    rows = [{"path": path, "sha256": digest, "size": size}
            for path, digest, size in run.runtime_closure]
    paths = {row["path"] for row in rows}
    assert "mlx/lib/mlx.metallib" in paths
    assert any(path.startswith("mlx/core.") and path.endswith("-darwin.so")
               for path in paths)
    closure_bytes = canonical_json_bytes_v1({
        "schema": "relativity.tensor-mac-mlx-runtime-closure/v1",
        "artifacts": rows,
    })
    digest = hashlib.sha256(closure_bytes).hexdigest()
    assert dict(run.mac_trust.environment)["runtime_closure_sha256"] == digest
    assert json.loads(run.packets[0])["environment"][
        "runtime_closure_sha256"] == digest


def test_metallib_guard_uses_captured_bytes_after_path_replacement(tmp_path):
    script = tmp_path / "metallib_capture_check.py"
    script.write_text(
        "from pathlib import Path\n"
        "import sys, tempfile\n"
        "import relativity_kernel_dsl.tensor_mlx_native_v1 as n\n"
        "_, _, rows, files, digest = n._capture_mlx_runtime_closure_v1()\n"
        "with tempfile.TemporaryDirectory() as directory:\n"
        "    root = Path(directory) / 'site-packages'\n"
        "    for relative, payload in files:\n"
        "        target = root / relative\n"
        "        target.parent.mkdir(parents=True, exist_ok=True)\n"
        "        target.write_bytes(payload)\n"
        "    n._MLX_RUNTIME_ROOT_V1 = str(root)\n"
        "    sys.path = [p for p in sys.path if 'site-packages' not in p]\n"
        "    origin = n._preflight_mlx_core_identity_v1()\n"
        "    n._install_verified_metallib_guard_v1(root)\n"
        "    (root / 'mlx/lib/mlx.metallib').write_bytes(b'REPLACED')\n"
        "    n._preflight_mlx_core_identity_v1 = lambda: origin\n"
        "    module = n._load_trusted_mlx_core_v1()\n"
        "    assert module.__name__ == 'mlx.core'\n"
        "    assert n._verified_metallib_observation_v1()['loads'] == 1\n")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path("src").resolve())
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("field", "forged"), (
    ("mlx_version", "0.32.1"),
    ("platform_system", "Linux"),
    ("machine", "x86_64"),
    ("translated", "1"),
    ("gpu_name", "Software GPU"),
    ("device", "Device(cpu, 0)"),
))
def test_native_packet_rejects_non_apple_silicon_gpu_environment(field, forged):
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    forged_environment = dict(run.mac_trust.environment)
    forged_environment[field] = forged
    forged_trust = replace(
        run.mac_trust, environment=tuple(sorted(forged_environment.items())))
    value = json.loads(run.packets[0])
    value["environment"] = forged_environment

    with pytest.raises(TensorEvidenceErrorV1, match="trust/environment"):
        validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": canonical_json_bytes_v1(value),
                              "predecessor_packets": ()}),
            run.caller_trust, run.windows_bundle, forged_trust)


def test_gate1_rejects_a_shadowed_mlx_module_before_import(tmp_path):
    shadow = tmp_path / "shadow"
    package = shadow / "mlx"
    package.mkdir(parents=True)
    marker = tmp_path / "shadow-executed"
    (package / "__init__.py").write_text("")
    (package / "core.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join((str(shadow), str(Path("src").resolve())))
    result = subprocess.run(
        [sys.executable, "-c",
         "from relativity_kernel_dsl.tensor_mlx_native_v1 import probe_mlx_import_v1; "
         "probe_mlx_import_v1()"],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert "MLX core import identity mismatch" in result.stderr
    assert not marker.exists()


def test_gate1_rejects_a_self_sealed_fake_distribution_before_import(tmp_path):
    shadow = tmp_path / "shadow"
    package = shadow / "mlx"
    package.mkdir(parents=True)
    marker = tmp_path / "shadow-package-executed"
    (package / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n")
    live_core = native_mlx._preflight_mlx_core_identity_v1()
    payload = live_core.read_bytes() + b"SELF_SEALED_FAKE"
    fake_core = package / live_core.name
    fake_core.write_bytes(payload)
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(
        b"=").decode("ascii")
    metadata = shadow / "mlx-0.32.2.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: mlx\nVersion: 0.32.2\n")
    (metadata / "RECORD").write_text(
        f"mlx/{fake_core.name},sha256={digest},{len(payload)}\n")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join((str(shadow), str(Path("src").resolve())))
    result = subprocess.run(
        [sys.executable, "-c",
         "from relativity_kernel_dsl.tensor_mlx_native_v1 import probe_mlx_import_v1; "
         "probe_mlx_import_v1()"],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert "MLX core import identity mismatch" in result.stderr
    assert not marker.exists()


def test_gate1_rejects_a_self_sealed_namespace_extension(tmp_path):
    shadow = tmp_path / "shadow"
    package = shadow / "mlx"
    package.mkdir(parents=True)
    live_core = native_mlx._preflight_mlx_core_identity_v1()
    payload = live_core.read_bytes() + b"SELF_SEALED_NAMESPACE_EXTENSION"
    fake_core = package / live_core.name
    fake_core.write_bytes(payload)
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(
        b"=").decode("ascii")
    metadata = shadow / "mlx-0.32.2.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: mlx\nVersion: 0.32.2\n")
    (metadata / "RECORD").write_text(
        f"mlx/{fake_core.name},sha256={digest},{len(payload)}\n")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join((str(shadow), str(Path("src").resolve())))
    result = subprocess.run(
        [sys.executable, "-S", "-c",
         "from relativity_kernel_dsl.tensor_mlx_native_v1 import "
         "_preflight_mlx_core_identity_v1; _preflight_mlx_core_identity_v1()"],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert "MLX core import identity mismatch" in result.stderr


def test_gate1_rejects_a_modified_self_sealed_mlx_native_library(tmp_path):
    shadow = tmp_path / "shadow"
    package = shadow / "mlx"
    package.mkdir(parents=True)
    live_core = native_mlx._preflight_mlx_core_identity_v1()
    fake_core = package / live_core.name
    fake_core.write_bytes(live_core.read_bytes())
    core_digest = base64.urlsafe_b64encode(
        hashlib.sha256(fake_core.read_bytes()).digest()).rstrip(b"=").decode("ascii")
    mlx_metadata = shadow / "mlx-0.32.2.dist-info"
    mlx_metadata.mkdir()
    (mlx_metadata / "METADATA").write_text("Name: mlx\nVersion: 0.32.2\n")
    (mlx_metadata / "RECORD").write_text(
        f"mlx/{fake_core.name},sha256={core_digest},{fake_core.stat().st_size}\n")

    metal = importlib.metadata.distribution("mlx-metal")
    library_dir = package / "lib"
    library_dir.mkdir()
    records = []
    for name in ("libmlx.dylib", "libjaccl.dylib", "mlx.metallib"):
        source = Path(str(metal.locate_file(f"mlx/lib/{name}")))
        payload = source.read_bytes()
        if name == "libmlx.dylib":
            payload += b"SELF_SEALED_NATIVE_LIBRARY"
        target = library_dir / name
        target.write_bytes(payload)
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(
            b"=").decode("ascii")
        records.append(f"mlx/lib/{name},sha256={digest},{len(payload)}")
    metal_metadata = shadow / "mlx_metal-0.32.2.dist-info"
    metal_metadata.mkdir()
    (metal_metadata / "METADATA").write_text("Name: mlx-metal\nVersion: 0.32.2\n")
    (metal_metadata / "RECORD").write_text("\n".join(records) + "\n")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join((str(shadow), str(Path("src").resolve())))
    result = subprocess.run(
        [sys.executable, "-S", "-c",
         "from relativity_kernel_dsl.tensor_mlx_native_v1 import "
         "_preflight_mlx_core_identity_v1; _preflight_mlx_core_identity_v1()"],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert "MLX core import identity mismatch" in result.stderr


@pytest.mark.parametrize("variable", (
    "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH", "DYLD_FALLBACK_FRAMEWORK_PATH",
    "DYLD_INSERT_LIBRARIES", "DYLD_IMAGE_SUFFIX",
    "DYLD_VERSIONED_LIBRARY_PATH", "DYLD_VERSIONED_FRAMEWORK_PATH",
    "DYLD_ROOT_PATH",
))
def test_gate1_rejects_dynamic_loader_path_injection(tmp_path, variable):
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path("src").resolve())
    environment[variable] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c",
         "from relativity_kernel_dsl.tensor_mlx_native_v1 import "
         "_preflight_mlx_core_identity_v1; _preflight_mlx_core_identity_v1()"],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode != 0
    if variable != "DYLD_INSERT_LIBRARIES":
        assert "MLX core import identity mismatch" in result.stderr


def test_gate1_rejects_a_preloaded_forged_core_module():
    script = (
        "import sys, types; "
        "import relativity_kernel_dsl.tensor_mlx_native_v1 as n; "
        "m=types.ModuleType('mlx.core'); "
        "m.__file__=str(n._preflight_mlx_core_identity_v1()); "
        "sys.modules['mlx.core']=m; "
        "n.probe_mlx_import_v1()")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path("src").resolve())
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert "MLX core import identity mismatch" in result.stderr


def test_gate1_does_not_execute_meta_path_distribution_discovery(tmp_path):
    marker = tmp_path / "distribution-finder-executed"
    script = tmp_path / "distribution_finder_attack.py"
    script.write_text(f"""
from pathlib import Path
import sys
import relativity_kernel_dsl.tensor_mlx_native_v1 as native

class Finder:
    def find_spec(self, fullname, path=None, target=None):
        return None

    def find_distributions(self, context=None):
        Path({str(marker)!r}).write_text("executed")
        return ()

sys.meta_path.insert(0, Finder())
native.probe_mlx_import_v1()
""")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path("src").resolve())
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    assert not marker.exists()


def test_gate1_bypasses_a_malicious_meta_path_finder(tmp_path):
    marker = tmp_path / "meta-path-executed"
    script = tmp_path / "meta_path_attack.py"
    script.write_text(f"""
import importlib.abc
import importlib.util
from pathlib import Path
import sys
import relativity_kernel_dsl.tensor_mlx_native_v1 as native

origin = str(native._preflight_mlx_core_identity_v1())

class Loader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if module.__name__ == "mlx.core":
            module.__file__ = origin
            Path({str(marker)!r}).write_text("executed")

class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mlx":
            return importlib.util.spec_from_loader(fullname, Loader(), is_package=True)
        if fullname == "mlx.core":
            return importlib.util.spec_from_loader(fullname, Loader())
        return None

sys.meta_path.insert(0, Finder())
native.probe_mlx_import_v1()
""")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path("src").resolve())
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    assert not marker.exists()


def test_gate1_rejects_a_subclassed_extension_loader(tmp_path):
    marker = tmp_path / "path-loader-executed"
    script = tmp_path / "path_loader_attack.py"
    script.write_text(f"""
import importlib.machinery
import importlib.util
from pathlib import Path
import sys
import relativity_kernel_dsl.tensor_mlx_native_v1 as native

origin = native._preflight_mlx_core_identity_v1()

class Loader(importlib.machinery.ExtensionFileLoader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = str(origin)
        Path({str(marker)!r}).write_text("executed")

class Finder:
    def find_spec(self, fullname, target=None):
        if fullname == "mlx.core":
            return importlib.util.spec_from_loader(
                fullname, Loader(fullname, str(origin)), origin=str(origin))
        return None

sys.path_importer_cache[str(origin.parent)] = Finder()
native.probe_mlx_import_v1()
""")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path("src").resolve())
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert "MLX core import identity mismatch" in result.stderr
    assert not marker.exists()


def test_isolated_run_does_not_reuse_a_mutated_parent_mlx_callable(monkeypatch):
    probe_mlx_import_v1()
    mx = importlib.import_module("mlx.core")
    original_array = mx.array
    called = False

    def forged_array(*args, **kwargs):
        nonlocal called
        called = True
        return original_array(*args, **kwargs)

    monkeypatch.setattr(mx, "array", forged_array)

    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    assert len(run.packets) == len(MAC_GATES_V1)
    assert not called


def test_gate2_first_compile_runs_the_frozen_transformer_with_shapes():
    assert probe_mlx_first_compile_v1(GOLDEN, REVIEWED_MANIFEST_SHA256) == {
        "api": "mx.compile", "invocation": "first", "shapeless": False,
        "compiled": True,
    }


def test_gate3_eval_exports_all_checkpoints_as_owned_f32_bytes():
    observation = probe_mlx_eval_export_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    expected = json.loads((GOLDEN / "transformer/complete-v1.json").read_bytes())[
        "checkpoints"]
    assert observation["api"] == "mx.eval"
    assert observation["host_copy"] == "owned-bytes"
    rows = observation["checkpoints"]
    assert [row["id"] for row in rows] == [row["id"] for row in expected]
    for row, reference in zip(rows, expected):
        payload = bytes.fromhex(row["data_le_hex"])
        assert row["shape"] == reference["shape"]
        assert row["sha256"] == hashlib.sha256(payload).hexdigest()
        element_count = 1
        for dimension in row["shape"]:
            element_count *= dimension
        assert len(payload) == 4 * element_count
    assert next(row for row in rows if row["id"] == "q")["data_le_hex"] != next(
        row for row in expected if row["id"] == "q")["data_le_hex"]


def test_gate4_every_native_checkpoint_passes_frozen_stdlib_tolerance():
    observation = probe_mlx_stdlib_parity_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    assert observation["formula"] == "abs<=1e-5+1e-4*abs(reference)"
    rows = observation["checkpoints"]
    assert len(rows) == 34
    assert all(row["first_failure"] is None for row in rows)
    assert all(type(row["max_abs"]) is float and type(row["max_rel"]) is float
               for row in rows)
    assert next(row for row in rows if row["id"] == "q")["max_abs"] > 0.0


def test_gate5_complete_native_bridge_is_an_ordered_validated_packet_chain():
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    assert len(run.packets) == len(MAC_GATES_V1)
    assert [json.loads(packet)["gate"] for packet in run.packets] == list(MAC_GATES_V1)
    final_observation = json.loads(run.packets[-1])["observations"]
    assert final_observation["final_bridge"] is True
    assert final_observation["all_prior_gates_complete"] is True
    assert final_observation["windows_predecessor"] == (
        "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN")
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    for index, packet in enumerate(run.packets):
        assert validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": packet,
                              "predecessor_packets": run.packets[:index]}),
            run.caller_trust, bundle, run.mac_trust)


def test_final_bridge_reattests_loaded_native_images_and_metallib():
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    first = json.loads(run.packets[0])["observations"]
    final = json.loads(run.packets[-1])["observations"]
    assert final["loaded_native_images"] == first["loaded_native_images"]
    assert final["metallib"] == first["metallib"]


def test_native_evidence_writer_publishes_separate_measured_candidate(tmp_path):
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    target = tmp_path / "tensor-mlx-mac-001"
    manifest_path = write_tensor_mlx_mac_evidence_v1(
        run, target, REVIEWED_MANIFEST_SHA256)
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["status"] == "MEASURED_AWAITING_INDEPENDENT_REVIEW"
    assert manifest["final_gate"] == "PASS_TENSOR_MLX_BRIDGE"
    assert manifest["windows_manifest_sha256"] == REVIEWED_MANIFEST_SHA256
    assert manifest["nonclaims"] == {
        "independent_review": False, "model_runtime_mlx_executable": False,
        "native_memory_observed": False, "native_msl_validated": False,
        "performance": False,
    }
    assert len(manifest["artifacts"]) == 5
    for gate, packet, artifact in zip(MAC_GATES_V1, run.packets,
                                      manifest["artifacts"]):
        path = target / artifact["path"]
        assert path.read_bytes() == packet
        assert json.loads(packet)["gate"] == gate
        assert artifact["sha256"] == hashlib.sha256(packet).hexdigest()


def test_run_rejects_an_unreviewed_manifest_before_executing_lowered_source(tmp_path):
    golden = tmp_path / "tensor-ir-v1"
    shutil.copytree(GOLDEN, golden)
    lowered = golden / "mlx/lowered-v1.py"
    attack = b'raise RuntimeError("UNTRUSTED_SOURCE_EXECUTED")\n' + lowered.read_bytes()
    lowered.write_bytes(attack)
    manifest_path = golden / "manifest-v1.json"
    manifest = json.loads(manifest_path.read_bytes())
    row = next(item for item in manifest["artifacts"]
               if item["path"] == "mlx/lowered-v1.py")
    row["sha256"] = hashlib.sha256(attack).hexdigest()
    row["size"] = len(attack)
    manifest_path.write_bytes(canonical_json_bytes_v1(manifest))

    with pytest.raises(TensorEvidenceErrorV1, match="predecessor/trust"):
        run_tensor_mlx_mac_continuation_v1(golden, REVIEWED_MANIFEST_SHA256)


def test_compile_probe_requires_reviewed_manifest_before_executing_source(tmp_path):
    golden = tmp_path / "tensor-ir-v1"
    shutil.copytree(GOLDEN, golden)
    lowered = golden / "mlx/lowered-v1.py"
    attack = b'raise RuntimeError("UNTRUSTED_SOURCE_EXECUTED")\n' + lowered.read_bytes()
    lowered.write_bytes(attack)
    manifest_path = golden / "manifest-v1.json"
    manifest = json.loads(manifest_path.read_bytes())
    row = next(item for item in manifest["artifacts"]
               if item["path"] == "mlx/lowered-v1.py")
    row["sha256"] = hashlib.sha256(attack).hexdigest()
    row["size"] = len(attack)
    manifest_path.write_bytes(canonical_json_bytes_v1(manifest))

    with pytest.raises(TensorEvidenceErrorV1, match="predecessor/trust"):
        probe_mlx_first_compile_v1(golden, REVIEWED_MANIFEST_SHA256)


def test_parity_packet_cannot_substitute_bytes_from_its_eval_predecessor():
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    parity = json.loads(run.packets[3])
    row = next(item for item in parity["observations"]["checkpoints"]
               if item["id"] == "q")
    assert row["observed_le_hex"] != row["reference_le_hex"]
    row["observed_le_hex"] = row["reference_le_hex"]
    row["max_abs"] = 0.0
    row["max_rel"] = 0.0
    forged = canonical_json_bytes_v1(parity)

    with pytest.raises(TensorEvidenceErrorV1, match="gate observation"):
        validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": forged,
                              "predecessor_packets": run.packets[:3]}),
            run.caller_trust, read_tensor_evidence_bundle_v1(GOLDEN),
            run.mac_trust)


def test_evidence_writer_rejects_an_incomplete_forged_run(tmp_path):
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    incomplete = replace(run, packets=())
    target = tmp_path / "incomplete"

    with pytest.raises(TensorEvidenceErrorV1, match="complete validated run"):
        write_tensor_mlx_mac_evidence_v1(
            incomplete, target, REVIEWED_MANIFEST_SHA256)
    assert not target.exists()


def test_compile_probe_executes_the_reviewed_immutable_snapshot(tmp_path, monkeypatch):
    golden = tmp_path / "tensor-ir-v1"
    shutil.copytree(GOLDEN, golden)
    original_check = native_mlx._assert_reviewed_manifest

    def mutate_disk_after_review(path, reviewed_sha256):
        snapshot = original_check(path, reviewed_sha256)
        lowered = path / "mlx/lowered-v1.py"
        attack = b'raise RuntimeError("TOCTOU_UNTRUSTED_SOURCE_EXECUTED")\n' + lowered.read_bytes()
        lowered.write_bytes(attack)
        manifest_path = path / "manifest-v1.json"
        manifest = json.loads(manifest_path.read_bytes())
        row = next(item for item in manifest["artifacts"]
                   if item["path"] == "mlx/lowered-v1.py")
        row["sha256"] = hashlib.sha256(attack).hexdigest()
        row["size"] = len(attack)
        manifest_path.write_bytes(canonical_json_bytes_v1(manifest))
        return snapshot

    monkeypatch.setattr(native_mlx, "_assert_reviewed_manifest",
                        mutate_disk_after_review)
    assert probe_mlx_first_compile_v1(golden, REVIEWED_MANIFEST_SHA256)[
        "compiled"] is True


@pytest.mark.parametrize("metric", ("max_abs", "max_rel"))
def test_parity_packet_rejects_boolean_numeric_metrics(metric):
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    parity = json.loads(run.packets[3])
    row = next(item for item in parity["observations"]["checkpoints"]
               if item["max_abs"] == 0.0)
    row[metric] = False
    forged = canonical_json_bytes_v1(parity)

    with pytest.raises(TensorEvidenceErrorV1, match="gate observation"):
        validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": forged,
                              "predecessor_packets": run.packets[:3]}),
            run.caller_trust, run.windows_bundle, run.mac_trust)


@pytest.mark.parametrize(("gate_index", "field", "integer"), (
    (0, "imported", 1),
    (1, "compiled", 1),
    (1, "shapeless", 0),
    (4, "final_bridge", 1),
    (4, "all_prior_gates_complete", 1),
))
def test_boolean_gate_observations_reject_equal_integers(
        gate_index, field, integer):
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    value = json.loads(run.packets[gate_index])
    value["observations"][field] = integer
    forged = canonical_json_bytes_v1(value)

    with pytest.raises(TensorEvidenceErrorV1, match="gate observation"):
        validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": forged,
                              "predecessor_packets": run.packets[:gate_index]}),
            run.caller_trust, run.windows_bundle, run.mac_trust)


@pytest.fixture(scope="module")
def metallib_load_count_run():
    return run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)


@pytest.mark.parametrize("gate_index", (0, 4), ids=("import", "final"))
@pytest.mark.parametrize("validation_target", ("gate", "complete-chain"))
@pytest.mark.parametrize(("loads", "accepted"), (
    pytest.param(True, False, id="bool-true"),
    pytest.param(False, False, id="bool-false"),
    pytest.param(1.0, False, id="float-one"),
    pytest.param(0.0, False, id="float-zero"),
    pytest.param("1", False, id="string-one"),
    pytest.param(0, False, id="integer-zero"),
    pytest.param(2, False, id="integer-multiple"),
    pytest.param(1, True, id="exact-integer-one"),
))
def test_metallib_load_count_requires_exact_integer_one(
        metallib_load_count_run, gate_index, validation_target, loads, accepted):
    run = metallib_load_count_run
    values = [json.loads(packet) for packet in run.packets]
    values[gate_index]["observations"]["metallib"]["loads"] = loads
    packets = []
    predecessor = run.windows_bundle["manifest-v1.json"]
    for value in values:
        value["predecessor_packet_sha256"] = hashlib.sha256(predecessor).hexdigest()
        packet = canonical_json_bytes_v1(value)
        packets.append(packet)
        predecessor = packet
    assert len(packets) == len(MAC_GATES_V1) == 5
    decoded_loads = json.loads(packets[gate_index])["observations"]["metallib"]["loads"]
    assert type(decoded_loads) is type(loads)
    assert decoded_loads == loads
    index = gate_index if validation_target == "gate" else len(packets) - 1
    candidate = MappingProxyType({
        "packet": packets[index], "predecessor_packets": tuple(packets[:index]),
    })
    if accepted:
        assert tuple(packets) == run.packets
        assert validate_native_mac_tensor_packet_v1(
            candidate, run.caller_trust, run.windows_bundle, run.mac_trust) is True
    else:
        with pytest.raises(TensorEvidenceErrorV1, match="gate observation"):
            validate_native_mac_tensor_packet_v1(
                candidate, run.caller_trust, run.windows_bundle, run.mac_trust)


def test_run_executes_native_probes_in_gate_order(monkeypatch):
    events = []

    def record(name, function):
        def wrapped(*args, **kwargs):
            events.append(name)
            return function(*args, **kwargs)
        return wrapped

    monkeypatch.setattr(
        native_mlx, "probe_mlx_import_v1",
        record("import", native_mlx.probe_mlx_import_v1))
    monkeypatch.setattr(
        native_mlx, "_probe_mlx_first_compile_from_bundle_v1",
        record("compile", native_mlx._probe_mlx_first_compile_from_bundle_v1))
    monkeypatch.setattr(
        native_mlx, "_probe_mlx_eval_export_from_bundle_v1",
        record("eval", native_mlx._probe_mlx_eval_export_from_bundle_v1))
    monkeypatch.setattr(
        native_mlx, "_parity_observation",
        record("parity", native_mlx._parity_observation))

    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    closure_rows, _, closure_sha256 = native_mlx._capture_python_source_closure_v1(bundle)
    monkeypatch.setattr(
        native_mlx, "_EXECUTED_SOURCE_CLOSURE_ROWS_V1", closure_rows)
    monkeypatch.setattr(
        native_mlx, "_EXECUTED_SOURCE_CLOSURE_SHA256_V1", closure_sha256)
    runtime_root, _, runtime_rows, _, runtime_sha256 = (
        native_mlx._capture_mlx_runtime_closure_v1())
    monkeypatch.setattr(
        native_mlx, "_EXECUTED_RUNTIME_CLOSURE_ROWS_V1", runtime_rows)
    monkeypatch.setattr(
        native_mlx, "_EXECUTED_RUNTIME_CLOSURE_SHA256_V1", runtime_sha256)
    monkeypatch.setattr(native_mlx, "_MLX_RUNTIME_ROOT_V1", str(runtime_root))
    native_mlx._run_tensor_mlx_mac_bundle_v1(
        bundle, REVIEWED_MANIFEST_SHA256)

    assert events == ["import", "compile", "eval", "parity"]


def test_eval_packet_rejects_boolean_shape_dimensions():
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    evaluation = json.loads(run.packets[2])
    row = next(item for item in evaluation["observations"]["checkpoints"]
               if item["shape"] and item["shape"][0] == 1)
    row["shape"][0] = True
    forged = canonical_json_bytes_v1(evaluation)

    with pytest.raises(TensorEvidenceErrorV1, match="gate observation"):
        validate_native_mac_tensor_packet_v1(
            MappingProxyType({"packet": forged,
                              "predecessor_packets": run.packets[:2]}),
            run.caller_trust, run.windows_bundle, run.mac_trust)


def test_evidence_writer_rejects_forged_runtime_environment(tmp_path):
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    forged_environment = tuple((name, "FORGED") for name, _ in run.mac_trust.environment)
    forged_trust = replace(run.mac_trust, environment=forged_environment)
    packets = []
    predecessor = run.windows_bundle["manifest-v1.json"]
    for original in run.packets:
        value = json.loads(original)
        value["environment"] = dict(forged_environment)
        value["predecessor_packet_sha256"] = hashlib.sha256(predecessor).hexdigest()
        packet = canonical_json_bytes_v1(value)
        packets.append(packet)
        predecessor = packet
    forged_run = replace(run, packets=tuple(packets), mac_trust=forged_trust)

    with pytest.raises(TensorEvidenceErrorV1, match="live execution"):
        write_tensor_mlx_mac_evidence_v1(
            forged_run, tmp_path / "forged", REVIEWED_MANIFEST_SHA256)


def test_evidence_writer_requires_external_windows_manifest_trust(tmp_path):
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)

    with pytest.raises(TensorEvidenceErrorV1, match="external Windows trust"):
        write_tensor_mlx_mac_evidence_v1(run, tmp_path / "forged", "0" * 64)


def test_evidence_writer_reexecutes_before_publishing_measurements(tmp_path):
    run = run_tensor_mlx_mac_continuation_v1(GOLDEN, REVIEWED_MANIFEST_SHA256)
    values = [json.loads(packet) for packet in run.packets]
    eval_row = next(row for row in values[2]["observations"]["checkpoints"]
                    if row["id"] == "q")
    parity_row = next(row for row in values[3]["observations"]["checkpoints"]
                      if row["id"] == "q")
    assert eval_row["data_le_hex"] != parity_row["reference_le_hex"]
    payload = bytes.fromhex(parity_row["reference_le_hex"])
    eval_row["data_le_hex"] = payload.hex()
    eval_row["sha256"] = hashlib.sha256(payload).hexdigest()
    parity_row["observed_le_hex"] = payload.hex()
    parity_row["max_abs"] = 0.0
    parity_row["max_rel"] = 0.0
    packets = []
    predecessor = run.windows_bundle["manifest-v1.json"]
    for value in values:
        value["predecessor_packet_sha256"] = hashlib.sha256(predecessor).hexdigest()
        packet = canonical_json_bytes_v1(value)
        packets.append(packet)
        predecessor = packet
    forged_run = replace(run, packets=tuple(packets))

    with pytest.raises(TensorEvidenceErrorV1, match="live execution"):
        write_tensor_mlx_mac_evidence_v1(
            forged_run, tmp_path / "forged", REVIEWED_MANIFEST_SHA256)


def test_import_gate_begins_before_environment_measurement(monkeypatch):
    events = []
    original_probe = native_mlx.probe_mlx_import_v1
    original_measure = native_mlx._measure_mac_trust_v1

    def probe():
        events.append("import-gate")
        return original_probe()

    def measure():
        events.append("environment-measurement")
        return original_measure()

    monkeypatch.setattr(native_mlx, "probe_mlx_import_v1", probe)
    monkeypatch.setattr(native_mlx, "_measure_mac_trust_v1", measure)
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    closure_rows, _, closure_sha256 = native_mlx._capture_python_source_closure_v1(bundle)
    monkeypatch.setattr(
        native_mlx, "_EXECUTED_SOURCE_CLOSURE_ROWS_V1", closure_rows)
    monkeypatch.setattr(
        native_mlx, "_EXECUTED_SOURCE_CLOSURE_SHA256_V1", closure_sha256)
    runtime_root, _, runtime_rows, _, runtime_sha256 = (
        native_mlx._capture_mlx_runtime_closure_v1())
    monkeypatch.setattr(
        native_mlx, "_EXECUTED_RUNTIME_CLOSURE_ROWS_V1", runtime_rows)
    monkeypatch.setattr(
        native_mlx, "_EXECUTED_RUNTIME_CLOSURE_SHA256_V1", runtime_sha256)
    monkeypatch.setattr(native_mlx, "_MLX_RUNTIME_ROOT_V1", str(runtime_root))

    native_mlx._run_tensor_mlx_mac_bundle_v1(
        bundle, REVIEWED_MANIFEST_SHA256)

    assert events[:2] == ["import-gate", "environment-measurement"]
