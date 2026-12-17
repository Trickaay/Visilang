# Typed records and bounded spatial fields v1

This opt-in **CPU reference** adds typed record storage over the existing
LayoutIR-v1 planner/packer and a bounded 2D/3D block-sparse field. It does not
extend the kernel grammar, VisiLang evidence declarations, source registry,
DSPy capability catalog, runtime adapters, or their arithmetic contracts.
Record declarations are accepted by `parse_record_v1` and `relativity-fields`.
They are not accepted inside existing `.rfrk` or VisiLang programs.

## Record declaration

```text
record Particle:
    position: vec3
    velocity: vec3
    count: i32
    weight: f32
```

One record per source, exactly four spaces per member, ASCII identifiers up to
64 characters, 1–16 unique members. No methods, inheritance, nesting, arrays,
defaults, executable Python, or implicit coercion. Supported member types are
`i32`, `u32`, `f32`, `vec2`, `vec3`, and `vec4`. Vectors contain binary32 components.
The versioned schema carries `numeric_profile=layout32-v1` explicitly.

`make_record_v1(schema, values)` requires an exact dictionary containing every
member exactly once. Integers must be exact nonbool Python integers in range;
float components must be finite in-range Python floats. Vector inputs are exact
tuples. Construction rounds floats once to binary32 using the existing storage
policy. Signed zero and subnormals are preserved. Unknown profiles, `f64`, and
unbounded `int` are rejected; existing exact-integer/float64 experiments retain
their separate APIs and unchanged contracts.

`member_v1(schema, record, name)` provides checked named access. Values bind the
ordered schema digest. `pack_records_v1(schema, records, layout)` accepts an
immutable tuple of values and returns immutable physical buffers;
`unpack_records_v1` validates and reconstructs them. `plan_record_layout_v1`
exposes the actual TypedIR, logical sidecar, resolved domain and physical plan.
An empty metadata loop is generated for domain resolution and never dispatched.

`DENSE` uses one standalone array per member. `SOA` groups those member arrays
as a logical bundle. `AOS` interleaves members in declaration order. All reuse
the existing little-endian ABI, including vec3's 12-byte payload in a 16-byte
slot and zero padding. Dense and SoA may have identical column bytes while
retaining different ownership identities. Maximum record extent: 16,384;
maximum physical buffer payload budget: 16 MiB. Empty extents have empty buffers.

## Sparse state contract

`SparseSpecV1(record, shape, tile_shape, max_blocks, layout)` defines an immutable
field. Domains have two or three axes, each 1–1024, total volume at most
1,048,576. Tile axes are 1–16, total volume at most 512. There are at most 256
allocated blocks, and declared block capacity times tile volume cannot exceed
16,384 records or the 16 MiB payload budget. These limits are fixed for v1.

- `empty_sparse_v1` allocates no blocks.
- `activate_v1` explicitly activates one cell, allocating its tile when needed.
  A new tile contains positive-zero records and an independent per-cell bitmask.
- `write_v1` requires an active cell and a matching typed record.
- `read_v1` returns canonical positive zero for inactive cells. `is_active_v1`
  distinguishes inactive cells from active zero-valued cells.
- `deactivate_v1` clears the value and bit; removing a tile's last active cell
  releases that tile. Repeated activation/deactivation is idempotent.
- Each operation returns a new immutable state. Failures preserve the input.
- Coordinates are zero-based exact nonbool integer tuples. Out-of-domain reads
  and writes fail; there is no implicit wrapping or clamping.
- Tiles and cells use row-major indexing (last axis fastest). Active iteration
  returns global lexicographic coordinate order, independent of arrival order.
- Partial boundary tiles retain full storage; outside-domain cells must remain
  inactive with positive-zero payloads. Topology is fixed within each state.

Every public operation validates the entire state and decodes allocated tiles.
This favors a clear checked reference over speed; point reads are not constant
time. Physical-buffer byte counts exclude Python objects, indices and masks.
No memory-efficiency or throughput claim follows from these counts. There is
no GPU allocator, parallel mutation, AMR, native dispatch, or automatic activation.

## Persistence and replay

`dump_sparse_v1` emits canonical JSON including the schema, full specification,
ordered block coordinates, activity masks and exact physical buffer hex.
`load_sparse_v1(bytes, expected_sha256)` requires an independently retained pin
and validates all bounds, ABI bytes, inactive values and boundary masks.

`create_replay_v1(spec, operations)` starts from empty and records up to 256
explicit operations with a snapshot digest after every step. Operations use
JSON objects, coordinate arrays, and member dictionaries for writes. JSON vector
arrays are converted to typed tuples. `replay_sparse_v1(bytes, expected_sha256)`
re-executes every operation and compares all intermediate and final digests.
Documents are limited to 40 MiB; noncanonical JSON, duplicate/extra keys,
wrong pins, invalid steps and divergent checkpoints fail closed.

Digests establish integrity relative to the caller's retained pin. A pin stored
beside untrusted data is not independent authentication. Records and replay
never grant source authority, admission, execution permission or evidence status
to VisiLang data. Existing workbench replay remains separate and unchanged.

## Use

```sh
python examples/record_sparse_example.py
relativity-fields schema cell.rfrrecord
relativity-fields run cell.rfrrecord config.json operations.json --output new-run
relativity-fields replay new-run/replay.json --sha256 RETAINED_DIGEST
python experiments/record_sparse_conformance/run_conformance.py --output new-conformance
```

Example `config.json`:

```json
{"shape":[8,8],"tile_shape":[2,2],"max_blocks":4,"layout":"AOS"}
```

Example `operations.json` for `record Cell:` with `count: i32`:

```json
[{"op":"activate","coordinate":[1,2]},
 {"op":"write","coordinate":[1,2],"values":{"count":7}}]
```

The CLI refuses existing output directories. It writes the replay, snapshot and
receipt only after a successful in-memory run/replay. Retain its digest separately.

The offline suite compares 24 cases: 2D/3D × dense/AoS/SoA × empty/edge/checkerboard/
full occupancy. It checks literal numeric payloads against Python struct packing,
dense/sparse equality, bounded integer neighbour stencils, reclamation, canonical
iteration, serialization and every replay checkpoint. Native backend execution,
concurrency and performance remain **NOT_RUN / NOT_QUALIFIED**.
