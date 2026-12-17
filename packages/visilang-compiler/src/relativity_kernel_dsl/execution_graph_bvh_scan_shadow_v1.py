"""Private Slice 10 frozen shadow of the real Scan-v1 BVH n=3 build path.

The builder validates fixed local source/compiler/host identities, then constructs
immutable declarations and resolves/classifies them.  It never creates a host,
observes an adapter/runtime, executes a node, or makes necessity/performance claims.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from .execution_graph_capabilities_v1 import (
    CapabilityResolutionV1,
    S4_CAPABILITY_CATALOG_V1,
    classify_and_measure_execution_graph_v1,
    dump_resolution_telemetry_v1,
)
from .execution_graph_v1 import (
    EffectV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
    SCHEMA_V1,
    dump_execution_graph_v1,
)


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PACKAGE = Path(__file__).resolve().parent
_ROOT = _PACKAGE.parents[1]
_SCENE_SOURCE = "src/relativity_kernel_dsl/kernels/bvh_pipeline_reduce_v1.rfrk"
_SCAN_SOURCE = "src/relativity_kernel_dsl/kernels/bvh_pipeline_scan_v1.rfrk"
_DOWNSTREAM_SOURCE = "src/relativity_kernel_dsl/kernels/bvh_pipeline_scan_v1_downstream.rfrk"
_COMPILER = "src/relativity_kernel_dsl/bvh_scan_v1.py"
_HOST = "src/relativity_kernel_dsl/gpu_bvh_pipeline_scan_v1.py"
_INHERITED_HOST = "src/relativity_kernel_dsl/gpu_bvh_pipeline_reduce_v1.py"
_EXPECTED_GRAPH_SHA256 = "4bb8fc855825f599d4d45489dd5f45265bad858e46794894d31558d44832268f"
_EXPECTED_TELEMETRY_SHA256 = "29258fc681d87732b38f82171624ac2bac4f5adc5c7074d21c5d7f54c3dea081"


@dataclass(frozen=True, slots=True)
class SourceIdentityV1:
    role: str
    path: str
    sha256: str

    def __post_init__(self) -> None:
        if type(self.role) is not str or not self.role or "\x00" in self.role:
            raise TypeError("source role must be an exact nonempty NUL-free string")
        if type(self.path) is not str or not self.path or "\x00" in self.path:
            raise TypeError("source path must be an exact nonempty NUL-free string")
        normalized = self.path.replace("\\", "/")
        if self.path.startswith(("/", "\\")) or ".." in normalized.split("/"):
            raise ValueError("source path must be stable and relative")
        if type(self.sha256) is not str or _SHA256.fullmatch(self.sha256) is None:
            raise ValueError("source sha256 must be one lowercase SHA-256")


_EXPECTED_SOURCE_IDENTITIES = (
    SourceIdentityV1(
        "scene-source", _SCENE_SOURCE,
        "5c4f1285488583b70c07b3e1bc5d6e99b87b55a3a2cc5acc4ddc7137a7049882",
    ),
    SourceIdentityV1(
        "scan-source", _SCAN_SOURCE,
        "e72773a3a03c5e37ca2ef574acc201d0682cea90a906c653d7537d89ef7d22e9",
    ),
    SourceIdentityV1(
        "downstream-source", _DOWNSTREAM_SOURCE,
        "62a92c803a045ffb0ad79d53b617a4aff492aab5e159cb16c1edd62cd69f184e",
    ),
    SourceIdentityV1(
        "compiler", _COMPILER,
        "6033baa196276b283b72e7c9bd0a369464ca14413cf79bfdbdc2cdc5adbc4d12",
    ),
    SourceIdentityV1(
        "host", _HOST,
        "24edfc6a9578d9107483dc8df16d16b3a9101201c257150a4db6184972f15395",
    ),
    SourceIdentityV1(
        "inherited-host", _INHERITED_HOST,
        "447bdcc2d782ce1bb79f13271a50eb5a2ef85485663466e8b3df33fa1f74a133",
    ),
)


@dataclass(frozen=True, slots=True)
class BVHScanShadowEvidenceV1:
    n: int
    n2: int
    source_identities: tuple[SourceIdentityV1, ...]
    graph_sha256: str
    telemetry_sha256: str

    def __post_init__(self) -> None:
        if type(self.n) is not int or type(self.n2) is not int or self.n != 3 or self.n2 != 5:
            raise ValueError("shadow evidence is fixed to n=3 and n2=5")
        if type(self.source_identities) is not tuple or len(self.source_identities) != 6:
            raise TypeError("source identities must be one exact six-item tuple")
        seen: set[int] = set()
        for row in self.source_identities:
            if type(row) is not SourceIdentityV1:
                raise TypeError("source identities must contain exact SourceIdentityV1 records")
            if id(row) in seen:
                raise ValueError("source identity aliases are not allowed")
            seen.add(id(row))
            row.__post_init__()
        for name, value in (
            ("graph_sha256", self.graph_sha256),
            ("telemetry_sha256", self.telemetry_sha256),
        ):
            if type(value) is not str or _SHA256.fullmatch(value) is None:
                raise ValueError(f"{name} must be one lowercase SHA-256")


@dataclass(frozen=True, slots=True)
class BVHScanShadowV1:
    graph: ExecutionGraphV1
    capability_resolution: CapabilityResolutionV1
    evidence: BVHScanShadowEvidenceV1

    def __post_init__(self) -> None:
        if type(self.graph) is not ExecutionGraphV1:
            raise TypeError("shadow graph must be an exact ExecutionGraphV1")
        if type(self.capability_resolution) is not CapabilityResolutionV1:
            raise TypeError("shadow capability resolution must be exact")
        if type(self.evidence) is not BVHScanShadowEvidenceV1:
            raise TypeError("shadow evidence must be exact")


def _validated_source_identities() -> tuple[SourceIdentityV1, ...]:
    """Read and validate every fixed identity before any graph construction."""
    validated: list[SourceIdentityV1] = []
    for expected in _EXPECTED_SOURCE_IDENTITIES:
        path = _ROOT / expected.path
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"{expected.role} source identity mismatch") from exc
        if digest != expected.sha256:
            raise ValueError(f"{expected.role} source identity mismatch")
        validated.append(SourceIdentityV1(expected.role, expected.path, expected.sha256))
    return tuple(validated)


def _origin(kind: str, source_id: str, line: int) -> Origin:
    return Origin(kind, source_id, line, 1)


def _resource(resource_id: str, line: int) -> ResourceDeclV1:
    return ResourceDeclV1(
        resource_id, resource_id,
        _origin("host-storage-buffer", _HOST, line),
    )


def _effects(*pairs: tuple[str, str]) -> tuple[EffectV1, ...]:
    return tuple(EffectV1(resource_id, mode) for resource_id, mode in pairs)


def _node(
    node_id: str,
    display_name: str,
    kind: str,
    operation_ref: str,
    effects: tuple[EffectV1, ...],
    depends_on: tuple[str, ...],
    source_id: str,
    line: int,
) -> NodeV1:
    return NodeV1(
        node_id, display_name, kind, operation_ref, effects, depends_on, None,
        _origin("recording-host-stage", source_id, line),
    )


def _build_graph() -> ExecutionGraphV1:
    resources = (
        _resource("positions", 98),
        _resource("bounds_min", 110),
        _resource("bounds_max", 111),
        _resource("morton", 99),
        _resource("morton_tmp", 100),
        _resource("prim_index", 101),
        _resource("prim_index_tmp", 102),
        _resource("hist", 103),
        _resource("prefix", 104),
        _resource("bvh_bmin", 105),
        _resource("bvh_bmax", 106),
        _resource("bvh_left", 107),
        _resource("bvh_right", 108),
        _resource("bvh_escape", 109),
    )
    nodes: list[NodeV1] = [
        _node(
            "upload_positions", "upload_positions", "HOST", "s4/execution-scope-v1",
            _effects(("positions", "WRITE")), (),
            _INHERITED_HOST, 262,
        ),
        _node(
            "scene_bounds", "scene_bounds", "COMPUTE", "s4/reduce-v1",
            _effects(
                ("positions", "READ"), ("bounds_min", "READ_WRITE"),
                ("bounds_max", "READ_WRITE"),
            ), (), _SCENE_SOURCE, 2,
        ),
        _node(
            "read_scene_bounds", "read_scene_bounds", "HOST", "s4/reduce-v1",
            _effects(("bounds_min", "READ"), ("bounds_max", "READ")),
            ("scene_bounds",), _HOST, 173,
        ),
        _node(
            "morton_encode", "morton_encode", "COMPUTE", "s4/execution-scope-v1",
            _effects(
                ("positions", "READ"), ("morton", "READ_WRITE"),
                ("prim_index", "READ_WRITE"),
            ), ("read_scene_bounds",), _DOWNSTREAM_SOURCE, 26,
        ),
    ]

    for digit, shift in enumerate((0, 8, 16, 24)):
        current = digit % 2
        code_in = ("morton", "morton_tmp")[current]
        code_out = ("morton_tmp", "morton")[current]
        index_in = ("prim_index", "prim_index_tmp")[current]
        index_out = ("prim_index_tmp", "prim_index")[current]
        nodes.extend((
            _node(
                f"digit{digit}_histogram", "radix_histogram_pass", "COMPUTE",
                "s4/execution-scope-v1",
                _effects(("hist", "READ_WRITE"), (code_in, "READ")), (),
                _DOWNSTREAM_SOURCE, 43,
            ),
            _node(
                f"digit{digit}_scan", "radix_bucket_offsets_scan_v1", "COMPUTE",
                "s4/scan-v1",
                _effects(("hist", "READ"), ("prefix", "READ_WRITE")), (),
                _SCAN_SOURCE, 4,
            ),
            _node(
                f"digit{digit}_prefix_validation", "prefix_validation", "HOST",
                "s4/scan-v1",
                _effects(("hist", "READ"), ("prefix", "READ")), (),
                _HOST, 252,
            ),
            _node(
                f"digit{digit}_scatter", "radix_scatter_pass", "COMPUTE",
                "s4/execution-scope-v1",
                _effects(
                    (code_in, "READ"), ("prefix", "READ_WRITE"),
                    (code_out, "READ_WRITE"), (index_out, "READ_WRITE"),
                    (index_in, "READ"),
                ), (), _DOWNSTREAM_SOURCE, 51,
            ),
        ))
        assert shift == digit * 8

    nodes.extend((
        _node(
            "karras_build", "karras_build", "COMPUTE", "s4/execution-scope-v1",
            _effects(
                ("morton", "READ"), ("bvh_left", "READ_WRITE"),
                ("bvh_right", "READ_WRITE"),
            ), (), _DOWNSTREAM_SOURCE, 76,
        ),
        _node(
            "init_leaves", "init_leaves", "COMPUTE", "s4/execution-scope-v1",
            _effects(
                ("bvh_left", "READ_WRITE"), ("bvh_right", "READ_WRITE")
            ), (),
            _DOWNSTREAM_SOURCE, 122,
        ),
    ))
    for iteration in range(5):
        nodes.append(_node(
            f"bounds_build_iter{iteration}", "bounds_build_iter", "COMPUTE",
            "s4/execution-scope-v1",
            _effects(
                ("bvh_left", "READ"), ("prim_index", "READ"),
                ("positions", "READ"), ("bvh_bmin", "READ_WRITE"),
                ("bvh_bmax", "READ_WRITE"), ("bvh_right", "READ"),
            ), (), _DOWNSTREAM_SOURCE, 133,
        ))
    nodes.append(_node(
        "seed_escape", "seed_escape", "HOST", "s4/execution-scope-v1",
        _effects(("bvh_escape", "WRITE")), ("bounds_build_iter4",), _HOST, 268,
    ))
    for iteration in range(5):
        nodes.append(_node(
            f"escape_index_iter{iteration}", "escape_index_iter", "COMPUTE",
            "s4/execution-scope-v1",
            _effects(
                ("bvh_left", "READ"), ("bvh_right", "READ"),
                ("bvh_escape", "READ_WRITE"),
            ), (), _DOWNSTREAM_SOURCE, 147,
        ))
    return ExecutionGraphV1(SCHEMA_V1, resources, tuple(nodes))


def _sha256_ascii(value: str) -> str:
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def build_bvh_scan_shadow_v1() -> BVHScanShadowV1:
    """Construct the fixed nonexecuting n=3 declaration after identity checks."""
    source_identities = _validated_source_identities()
    graph = _build_graph()
    capability_resolution = classify_and_measure_execution_graph_v1(
        graph, S4_CAPABILITY_CATALOG_V1,
    )
    graph_sha256 = _sha256_ascii(dump_execution_graph_v1(graph))
    telemetry_sha256 = _sha256_ascii(
        dump_resolution_telemetry_v1(capability_resolution.telemetry)
    )
    if graph_sha256 != _EXPECTED_GRAPH_SHA256 or telemetry_sha256 != _EXPECTED_TELEMETRY_SHA256:
        raise ValueError("frozen shadow construction mismatch")
    evidence = BVHScanShadowEvidenceV1(
        3, 5, source_identities, _EXPECTED_GRAPH_SHA256, _EXPECTED_TELEMETRY_SHA256,
    )
    shadow = BVHScanShadowV1(graph, capability_resolution, evidence)
    validate_bvh_scan_shadow_v1(shadow)
    return shadow


def validate_bvh_scan_shadow_v1(value: BVHScanShadowV1) -> None:
    """Fail closed unless all frozen declarations and derived evidence are exact."""
    try:
        if type(value) is not BVHScanShadowV1:
            raise TypeError("shadow must be an exact BVHScanShadowV1")
        value.__post_init__()
        source_identities = _validated_source_identities()
        expected_graph = _build_graph()
        expected_resolution = classify_and_measure_execution_graph_v1(
            expected_graph, S4_CAPABILITY_CATALOG_V1,
        )
        expected_evidence = BVHScanShadowEvidenceV1(
            3, 5, source_identities,
            _EXPECTED_GRAPH_SHA256, _EXPECTED_TELEMETRY_SHA256,
        )
        if _sha256_ascii(dump_execution_graph_v1(expected_graph)) != _EXPECTED_GRAPH_SHA256:
            raise ValueError("frozen graph hash differs")
        if _sha256_ascii(dump_resolution_telemetry_v1(
            expected_resolution.telemetry
        )) != _EXPECTED_TELEMETRY_SHA256:
            raise ValueError("frozen telemetry hash differs")
        if value.graph != expected_graph:
            raise ValueError("graph differs")
        if value.capability_resolution != expected_resolution:
            raise ValueError("capability resolution differs")
        if value.evidence != expected_evidence:
            raise ValueError("evidence differs")
        if _sha256_ascii(dump_execution_graph_v1(value.graph)) != value.evidence.graph_sha256:
            raise ValueError("graph hash differs")
        if _sha256_ascii(dump_resolution_telemetry_v1(
            value.capability_resolution.telemetry
        )) != value.evidence.telemetry_sha256:
            raise ValueError("telemetry hash differs")
    except Exception as exc:
        if type(exc) is ValueError and str(exc) == "shadow evidence mismatch":
            raise
        raise ValueError("shadow evidence mismatch") from exc
