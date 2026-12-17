"""ExecutionGraph-v1 resolver Slice 8: bounded legacy differential oracle."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

from relativity_kernel_dsl.execution_graph_legacy_adapter_v1 import (
    adapt_legacy_snapshot_v1,
    capture_legacy_frame_graph_v1,
)
from relativity_kernel_dsl.execution_graph_legacy_differential_v1 import (
    EXHAUSTIVE_CASES_V1,
    EXCLUDED_CASES_V1,
    RANDOM_CASES_V1,
    LegacyDifferentialEvidenceV1,
    check_legacy_differential_evidence_v1,
)
from relativity_kernel_dsl.execution_graph_v1 import ExecutionGraphValidationErrorV1


from _legacy_oracle import LEGACY_FRAME_GRAPH_LABEL, LEGACY_FRAME_GRAPH_SHA256, find_legacy_frame_graph, legacy_sha256, require_legacy_frame_graph
LEGACY_SOURCE_LABEL = LEGACY_FRAME_GRAPH_LABEL
LEGACY_SHA256 = LEGACY_FRAME_GRAPH_SHA256
RANDOM_SEED = 0x5A1CE8
HASH_SEEDS = ("0", "1", "7", "41", "31337")


def _load_legacy(tag: str = "main"):
    source = require_legacy_frame_graph()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == LEGACY_SHA256
    spec = importlib.util.spec_from_file_location(f"_trusted_frame_graph_slice8_{tag}", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def legacy():
    return _load_legacy()


def _digest(rows) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _powerset(resources: tuple[str, ...]):
    return tuple(
        tuple(resources[index] for index in range(len(resources)) if mask & (1 << index))
        for mask in range(1 << len(resources))
    )


def _encoded(values: tuple[str, ...], variant: int) -> tuple[str, ...]:
    """Three accepted spellings exercise order/repeat normalization."""
    if not values:
        return ()
    if variant % 3 == 0:
        return values
    if variant % 3 == 1:
        return tuple(reversed(values)) + (values[0],)
    return tuple(item for value in values for item in (value, value))


def _access_states(resources: tuple[str, ...]):
    # Exactly every normalized read-subset/write-subset pair, plus one disabled state.
    subsets = _powerset(resources)
    return ((False, (), ()),) + tuple(
        (True, reads, writes) for reads in subsets for writes in subsets
    )


def _spec_to_graph(legacy, spec):
    graph = legacy.FrameGraph()
    for index, row in enumerate(spec):
        enabled, reads, writes, kind, target = row
        pass_ = legacy.Pass(
            f"p{index}", kind, f"kernel-{index}", tuple(reads), tuple(writes), target
        )
        pass_.enabled = enabled
        graph.passes.append(pass_)
    return graph


def _outcome(graph, *, capture=capture_legacy_frame_graph_v1,
             adapt=adapt_legacy_snapshot_v1, oracle_resolve=None):
    resolve = oracle_resolve or (lambda value: value.resolve())
    expected_stages = tuple(tuple(pass_.name for pass_ in stage) for stage in resolve(graph))
    expected_resident = graph.resident_only()
    adapted = adapt(capture(graph))
    actual_stages = tuple(stage.node_ids for stage in adapted.resolution.stages)
    actual_resident = set(adapted.resident_candidates)
    mismatch = (actual_stages != expected_stages or actual_resident != expected_resident)
    row = (expected_stages, tuple(sorted(expected_resident)), actual_stages,
           tuple(sorted(actual_resident)))
    return mismatch, row


def _exhaustive_specs():
    """89,553 scheduling classes; metadata/repeat spellings rotate orthogonally.

    For each resource universe size 0..2 and pass count 0..4, the Cartesian
    product is exhaustive over one disabled state plus every active normalized
    (read subset, write subset) pair.  Kind, accepted target metadata, ordering,
    and repeat spellings do not affect legacy scheduling, so six metadata and
    three tuple-spelling variants are deterministically rotated across those
    scheduling classes instead of multiplying the bound by 18**passes.
    """
    ordinal = 0
    targets = (None, "backbuffer", "hdr")
    for resource_count in range(3):
        resources = tuple(f"r{i}" for i in range(resource_count))
        states = _access_states(resources)
        for pass_count in range(5):
            for state_vector in itertools.product(states, repeat=pass_count):
                rows = []
                for index, (enabled, reads, writes) in enumerate(state_vector):
                    token = ordinal + index
                    rows.append((
                        enabled,
                        _encoded(reads, token),
                        _encoded(writes, token // 3),
                        ("compute", "render")[token % 2],
                        targets[(token // 2) % len(targets)],
                    ))
                yield tuple(rows)
                ordinal += 1


def _random_specs():
    rng = random.Random(RANDOM_SEED)
    for case_index in range(RANDOM_CASES_V1):
        resource_count = rng.randint(1, 8)
        resources = tuple(f"rr{i}" for i in range(resource_count))
        rows = []
        for pass_index in range(rng.randint(5, 12)):
            reads = tuple(resource for resource in resources if rng.randrange(2))
            writes = tuple(resource for resource in resources if rng.randrange(2))
            rows.append((
                rng.randrange(5) != 0,
                _encoded(reads, rng.randrange(3)),
                _encoded(writes, rng.randrange(3)),
                ("compute", "render")[rng.randrange(2)],
                (None, "backbuffer", "hdr", f"target-{case_index % 5}")[rng.randrange(4)],
            ))
        yield tuple(rows)


def _run_specs(legacy, specs):
    input_rows = []
    output_rows = []
    mismatches = 0
    count = 0
    for spec in specs:
        graph = _spec_to_graph(legacy, spec)
        mismatch, output = _outcome(graph)
        mismatches += mismatch
        input_rows.append(spec)
        output_rows.append(output)
        count += 1
    return count, mismatches, _digest(input_rows), _digest(output_rows)


@pytest.fixture(scope="module")
def evidence(legacy):
    exhaustive = _run_specs(legacy, _exhaustive_specs())
    random_result = _run_specs(legacy, _random_specs())
    excluded_hash = _digest(_malformed_case_labels())
    return LegacyDifferentialEvidenceV1(
        exhaustive_cases=exhaustive[0],
        random_cases=random_result[0],
        excluded_cases=len(_malformed_case_labels()),
        mismatch_count=exhaustive[1] + random_result[1],
        exhaustive_input_sha256=exhaustive[2],
        exhaustive_output_sha256=exhaustive[3],
        random_input_sha256=random_result[2],
        random_output_sha256=random_result[3],
        excluded_sha256=excluded_hash,
    )


def _malformed_case_labels():
    return (
        "duplicate-active-name", "enabled-int", "enabled-string",
        "reads-list", "reads-string", "reads-item-int", "reads-item-empty",
        "writes-list", "writes-string", "writes-item-int", "writes-item-nul",
        "kind-unknown", "target-int", "name-int",
    )


def test_exhaustive_bound_is_transparent_complete_and_matches_frozen_evidence(evidence):
    expected = sum(
        sum((1 + (1 << resource_count) ** 2) ** pass_count for pass_count in range(5))
        for resource_count in range(3)
    )
    assert expected == 89_553 == EXHAUSTIVE_CASES_V1
    assert RANDOM_CASES_V1 == 256
    assert EXCLUDED_CASES_V1 == 14
    assert evidence.mismatch_count == 0
    assert check_legacy_differential_evidence_v1(evidence) is evidence


def test_evidence_record_is_exact_frozen_slotted_and_checker_rejects_caps_forgery_mutability(evidence):
    assert tuple(field.name for field in fields(LegacyDifferentialEvidenceV1)) == (
        "exhaustive_cases", "random_cases", "excluded_cases", "mismatch_count",
        "exhaustive_input_sha256", "exhaustive_output_sha256",
        "random_input_sha256", "random_output_sha256", "excluded_sha256",
    )
    assert not hasattr(evidence, "__dict__")
    with pytest.raises(FrozenInstanceError):
        evidence.mismatch_count = 1  # type: ignore[misc]
    values = [getattr(evidence, field.name) for field in fields(evidence)]
    for index, replacement in (
        (0, EXHAUSTIVE_CASES_V1 - 1), (1, RANDOM_CASES_V1 - 1),
        (2, EXCLUDED_CASES_V1 - 1), (3, 1), (4, "0" * 64), (5, "f" * 64),
    ):
        forged = values.copy()
        forged[index] = replacement
        with pytest.raises(ValueError):
            check_legacy_differential_evidence_v1(LegacyDifferentialEvidenceV1(*forged))
    with pytest.raises(TypeError):
        check_legacy_differential_evidence_v1(values)  # type: ignore[arg-type]


def test_excluded_malformed_domain_is_rejected_not_mismatched(legacy):
    def base():
        graph = legacy.FrameGraph()
        graph.compute("p", "k", reads=("r",), writes=("w",))
        return graph, graph.passes[0]

    malformed = []
    graph = legacy.FrameGraph()
    graph.compute("same", "a")
    graph.compute("same", "b")
    malformed.append(graph)
    for field, value in (
        ("enabled", 1), ("enabled", "yes"),
        ("reads", ["r"]), ("reads", "r"), ("reads", (1,)), ("reads", ("",)),
        ("writes", ["w"]), ("writes", "w"), ("writes", (1,)), ("writes", ("bad\x00",)),
        ("kind", "host"), ("target", 1), ("name", 1),
    ):
        graph, pass_ = base()
        setattr(pass_, field, value)
        malformed.append(graph)
    assert len(malformed) == EXCLUDED_CASES_V1
    for graph in malformed:
        with pytest.raises(ExecutionGraphValidationErrorV1) as caught:
            capture_legacy_frame_graph_v1(graph)
        assert tuple(
            (item.code, item.path, item.message) for item in caught.value.diagnostics
        ) == (("EG013", "legacy", "malformed legacy snapshot"),)


def test_poisoning_adapter_native_resolver_or_legacy_oracle_is_detected_independently(
    legacy, evidence, monkeypatch,
):
    import relativity_kernel_dsl.execution_graph_legacy_adapter_v1 as adapter_module
    from relativity_kernel_dsl.execution_graph_resolver_v1 import ResolutionV1

    spec = (
        (True, (), ("x",), "compute", None),
        (True, ("x",), (), "render", "hdr"),
    )

    # Adapter poison: capture a different, empty supported graph.
    graph = _spec_to_graph(legacy, spec)
    empty = legacy.FrameGraph()
    mismatch, _ = _outcome(
        graph, capture=lambda _graph: capture_legacy_frame_graph_v1(empty)
    )
    assert mismatch

    # Native resolver poison: retain capture/adaptation but erase native stages.
    graph = _spec_to_graph(legacy, spec)
    monkeypatch.setattr(
        adapter_module, "resolve_execution_graph_v1",
        lambda _graph: ResolutionV1((), (), (), ()),
    )
    mismatch, _ = _outcome(graph, adapt=adapter_module.adapt_legacy_snapshot_v1)
    assert mismatch
    monkeypatch.undo()

    # Oracle poison: lie about the trusted legacy stage order only.
    graph = _spec_to_graph(legacy, spec)
    mismatch, _ = _outcome(
        graph, oracle_resolve=lambda value: [list(reversed(value.passes))]
    )
    assert mismatch

    values = [getattr(evidence, field.name) for field in fields(evidence)]
    values[3] = 1
    with pytest.raises(ValueError, match="mismatch"):
        check_legacy_differential_evidence_v1(LegacyDifferentialEvidenceV1(*values))


def _child_script() -> str:
    return r'''
import hashlib, importlib.util, itertools, json, os, random, sys
repo, legacy_path, legacy_hash = sys.argv[1:]
sys.path.insert(0, repo + "/src")
assert hashlib.sha256(open(legacy_path, "rb").read()).hexdigest() == legacy_hash
from relativity_kernel_dsl.execution_graph_legacy_adapter_v1 import capture_legacy_frame_graph_v1, adapt_legacy_snapshot_v1
spec = importlib.util.spec_from_file_location("_trusted_frame_graph_slice8_child", legacy_path)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
rng = random.Random(0x5A1CE8)
rows = []
for case in range(256):
    resources = tuple(f"r{i}" for i in range(rng.randint(1, 8)))
    graph = module.FrameGraph()
    for index in range(rng.randint(5, 12)):
        reads = tuple(r for r in resources if rng.randrange(2)); writes = tuple(r for r in resources if rng.randrange(2))
        p = module.Pass(f"p{index}", ("compute", "render")[rng.randrange(2)], "k", reads, writes, (None, "hdr")[rng.randrange(2)])
        p.enabled = rng.randrange(5) != 0; graph.passes.append(p)
    expected = tuple(tuple(p.name for p in stage) for stage in graph.resolve())
    resident = tuple(sorted(graph.resident_only()))
    adapted = adapt_legacy_snapshot_v1(capture_legacy_frame_graph_v1(graph))
    actual = tuple(stage.node_ids for stage in adapted.resolution.stages)
    assert (expected, resident) == (actual, tuple(sorted(adapted.resident_candidates)))
    rows.append((expected, resident, actual, tuple(sorted(adapted.resident_candidates))))
print(hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
'''


def _child_digest(seed: str) -> str:
    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = seed
    completed = subprocess.run(
        [sys.executable, "-c", _child_script(), str(repo), str(require_legacy_frame_graph()), LEGACY_SHA256],
        check=True, capture_output=True, text=True, env=env,
    )
    return completed.stdout.strip()


def test_seeded_larger_random_graphs_are_fresh_process_hash_seed_and_concurrency_stable():
    require_legacy_frame_graph()
    with ThreadPoolExecutor(max_workers=len(HASH_SEEDS)) as pool:
        digests = tuple(pool.map(_child_digest, HASH_SEEDS))
    assert len(set(digests)) == 1
    assert digests == (
        "88e5f60f79429fdf2d748bca59f8001b39599688f1062a7bed95a4d014e9d94e",
    ) * len(HASH_SEEDS)


def test_production_differential_module_has_no_filesystem_or_dynamic_import_surface():
    module = sys.modules["relativity_kernel_dsl.execution_graph_legacy_differential_v1"]
    source = Path(module.__file__).read_text(encoding="utf-8")
    assert "pathlib" not in source and "importlib" not in source
    assert "open(" not in source and "Path(" not in source
    assert LEGACY_SOURCE_LABEL not in source and "frame_graph.py" not in source
