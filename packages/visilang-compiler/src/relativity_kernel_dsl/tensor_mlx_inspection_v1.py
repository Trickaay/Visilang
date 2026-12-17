"""Independent stdlib AST inspection for TensorIR-v1 MLX source.

This module deliberately does not import the source emitter.  It reconstructs the
closed lowering from public TensorIR records, parses every AST node, and compares
the complete source and declarative plan without importing or executing MLX.
"""
from __future__ import annotations

import ast
import hashlib
import json
import struct
from dataclasses import dataclass

from .tensor_ir_v1 import (
    BroadcastToAttributesV1, LayerNormAttributesV1, MatmulAttributesV1,
    ReductionAttributesV1, TensorOpcodeV1,
)
from .tensor_shapes_v1 import BoundTensorProgramV1

SOURCE_LIMIT_V1 = 1024 * 1024
NODE_LIMIT_V1 = 100_000
PROGRAM_SCHEMA_V1 = "relativity.tensor-mlx-program/v1"
INSPECTION_SCHEMA_V1 = "relativity.tensor-mlx-inspection/v1"
INSPECTOR_IDENTITY_V1 = "relativity.tensor-mlx-inspection-v1:stdlib-ast:v1"


@dataclass(frozen=True, slots=True)
class TensorMLXInspectedOperandV1:
    kind: str
    value: str | int | bool | float | tuple[object, ...]


@dataclass(frozen=True, slots=True)
class TensorMLXInspectedStatementV1:
    target: str
    function: str
    operands: tuple[TensorMLXInspectedOperandV1, ...]
    keywords: tuple[tuple[str, TensorMLXInspectedOperandV1], ...]
    dependencies: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TensorMLXSourceInspectionV1:
    schema: str
    source_sha256: str
    program_sha256: str
    node_count: int
    import_statement: str
    function_name: str
    arguments: tuple[str, ...]
    statements: tuple[TensorMLXInspectedStatementV1, ...]
    dependency_graph: tuple[tuple[str, tuple[str, ...]], ...]
    outputs: tuple[str, ...]
    complete_node_coverage: bool
    semantic_expansion_matches: bool
    canonical_source_matches: bool
    inspector_identity: str


class TensorMLXInspectionErrorV1(ValueError):
    def __init__(self, message: str):
        self.code = "TMLX102"
        self.message = message
        super().__init__(f"TMLX102: {message}")


def _name(identifier: str) -> str:
    return "v_" + hashlib.sha256(identifier.encode("ascii")).hexdigest()[:24]


def _temp(identifier: str, suffix: str) -> str:
    return "t_" + hashlib.sha256((identifier + "\x00" + suffix).encode("ascii")).hexdigest()[:24]


def _f32_hex_decimal(hex_text: str) -> str:
    return repr(struct.unpack("<f", bytes.fromhex(hex_text))[0])


def _f32(value: float) -> str:
    return repr(struct.unpack("<f", struct.pack("<f", value))[0])


def _ref(name: str) -> dict[str, str]:
    return {"ref": name}


def _literal(value: object) -> dict[str, object]:
    return {"literal": value}


def _call(target, function, args, keywords, shape, origin, generated):
    return {"target": target, "function": function, "args": list(args),
            "keywords": [[key, value] for key, value in keywords], "shape": list(shape),
            "origin_value_id": origin, "generated": generated}


def _shape(operation) -> tuple[int, ...]:
    return tuple(item.value for item in operation.result_type.shape)


def reconstruct_tensor_mlx_program_v1(program: BoundTensorProgramV1) -> dict[str, object]:
    """Independently expand public bound semantics into the closed declarative plan."""
    if type(program) is not BoundTensorProgramV1:
        raise TensorMLXInspectionErrorV1("program must be exact BoundTensorProgramV1")
    module = program.bound_module
    arguments = []
    for role, declarations in (("PARAMETER", module.parameters), ("CONSTANT", module.constants)):
        for declaration in declarations:
            arguments.append({"value_id": declaration.id.value, "name": _name(declaration.id.value),
                              "role": role, "shape": [x.value for x in declaration.type.shape]})
    names = {x.id.value: _name(x.id.value) for x in module.parameters + module.constants}
    rows: list[dict[str, object]] = []
    simple = {
        TensorOpcodeV1.NEG: "mx.negative", TensorOpcodeV1.ADD: "mx.add",
        TensorOpcodeV1.SUB: "mx.subtract", TensorOpcodeV1.MUL: "mx.multiply",
        TensorOpcodeV1.DIV: "mx.divide", TensorOpcodeV1.EXP: "mx.exp",
        TensorOpcodeV1.TANH: "mx.tanh", TensorOpcodeV1.SQRT: "mx.sqrt",
    }
    for operation in module.operations:
        oid = operation.id.value; out = _name(oid); shape = _shape(operation)
        operands = [names[x.value] for x in operation.operands]
        def add(target, function, args, keywords=(), generated=True, row_shape=shape):
            rows.append(_call(target, function, args, keywords, row_shape, oid, generated))
        if operation.opcode in simple:
            add(out, simple[operation.opcode], tuple(_ref(x) for x in operands), generated=False)
        elif operation.opcode is TensorOpcodeV1.BROADCAST_TO:
            assert type(operation.attributes) is BroadcastToAttributesV1
            target_shape = tuple(x.value for x in operation.attributes.shape)
            add(out, "mx.broadcast_to", (_ref(operands[0]), _literal(target_shape)), generated=False)
        elif operation.opcode is TensorOpcodeV1.MATMUL:
            assert type(operation.attributes) is MatmulAttributesV1
            lhs, rhs = operands
            if operation.attributes.transpose_lhs:
                temp = _temp(oid, "transpose_lhs")
                add(temp, "mx.swapaxes", (_ref(lhs), _literal(-1), _literal(-2)), row_shape=())
                lhs = temp
            if operation.attributes.transpose_rhs:
                temp = _temp(oid, "transpose_rhs")
                add(temp, "mx.swapaxes", (_ref(rhs), _literal(-1), _literal(-2)), row_shape=())
                rhs = temp
            add(out, "mx.matmul", (_ref(lhs), _ref(rhs)), generated=False)
        elif operation.opcode in (TensorOpcodeV1.REDUCE_SUM, TensorOpcodeV1.REDUCE_MEAN,
                                  TensorOpcodeV1.REDUCE_MAX):
            assert type(operation.attributes) is ReductionAttributesV1
            fn = {TensorOpcodeV1.REDUCE_SUM: "mx.sum", TensorOpcodeV1.REDUCE_MEAN: "mx.mean",
                  TensorOpcodeV1.REDUCE_MAX: "mx.max"}[operation.opcode]
            add(out, fn, (_ref(operands[0]),),
                (("axis", _literal(tuple(operation.attributes.axes))),
                 ("keepdims", _literal(operation.attributes.keepdims))), generated=False)
        elif operation.opcode is TensorOpcodeV1.SOFTMAX_LAST:
            maximum = _temp(oid, "maximum"); shifted = _temp(oid, "shifted")
            exponential = _temp(oid, "exponential"); denominator = _temp(oid, "denominator")
            add(maximum, "mx.max", (_ref(operands[0]),),
                (("axis", _literal((-1,))), ("keepdims", _literal(True))))
            add(shifted, "mx.subtract", (_ref(operands[0]), _ref(maximum)))
            add(exponential, "mx.exp", (_ref(shifted),))
            add(denominator, "mx.sum", (_ref(exponential),),
                (("axis", _literal((-1,))), ("keepdims", _literal(True))))
            add(out, "mx.divide", (_ref(exponential), _ref(denominator)), generated=False)
        elif operation.opcode is TensorOpcodeV1.LAYER_NORM:
            assert type(operation.attributes) is LayerNormAttributesV1
            axes = tuple(range(-operation.attributes.normalized_rank, 0))
            x, gamma, beta = operands
            mean = _temp(oid, "mean"); diff = _temp(oid, "diff"); square = _temp(oid, "square")
            variance = _temp(oid, "variance"); epsilon = _temp(oid, "epsilon")
            adjusted = _temp(oid, "adjusted"); root = _temp(oid, "root")
            normalized = _temp(oid, "normalized"); scaled = _temp(oid, "scaled")
            add(mean, "mx.mean", (_ref(x),), (("axis", _literal(axes)), ("keepdims", _literal(True))))
            add(diff, "mx.subtract", (_ref(x), _ref(mean)))
            add(square, "mx.multiply", (_ref(diff), _ref(diff)))
            add(variance, "mx.mean", (_ref(square),), (("axis", _literal(axes)), ("keepdims", _literal(True))))
            add(epsilon, "mx.array", (_literal(_f32_hex_decimal(operation.attributes.epsilon_le_hex)),),
                (("dtype", _literal("mx.float32")),), row_shape=())
            add(adjusted, "mx.add", (_ref(variance), _ref(epsilon)))
            add(root, "mx.sqrt", (_ref(adjusted),))
            add(normalized, "mx.divide", (_ref(diff), _ref(root)))
            add(scaled, "mx.multiply", (_ref(normalized), _ref(gamma)))
            add(out, "mx.add", (_ref(scaled), _ref(beta)), generated=False)
        elif operation.opcode is TensorOpcodeV1.GELU_TANH:
            x = operands[0]
            constants = (("half", _f32(.5)), ("one", _f32(1.0)),
                         ("cubic", _f32(.044715)),
                         ("scale", _f32((2.0 / 3.141592653589793) ** .5)))
            c = {}
            for suffix, value in constants:
                c[suffix] = _temp(oid, "constant_" + suffix)
                add(c[suffix], "mx.array", (_literal(value),),
                    (("dtype", _literal("mx.float32")),), row_shape=())
            x2 = _temp(oid, "square"); x3 = _temp(oid, "cube"); cubic = _temp(oid, "cubic_term")
            inner = _temp(oid, "inner"); scaled = _temp(oid, "scaled_inner")
            activated = _temp(oid, "tanh"); plus = _temp(oid, "one_plus")
            halfx = _temp(oid, "half_x")
            add(x2, "mx.multiply", (_ref(x), _ref(x))); add(x3, "mx.multiply", (_ref(x2), _ref(x)))
            add(cubic, "mx.multiply", (_ref(c["cubic"]), _ref(x3)))
            add(inner, "mx.add", (_ref(x), _ref(cubic)))
            add(scaled, "mx.multiply", (_ref(c["scale"]), _ref(inner)))
            add(activated, "mx.tanh", (_ref(scaled),)); add(plus, "mx.add", (_ref(c["one"]), _ref(activated)))
            add(halfx, "mx.multiply", (_ref(c["half"]), _ref(x)))
            add(out, "mx.multiply", (_ref(halfx), _ref(plus)), generated=False)
        else:
            raise TensorMLXInspectionErrorV1("unsupported opcode in semantic expansion")
        names[oid] = out
    outputs = [_name(item.value_id.value) for item in module.results]
    return {"schema": PROGRAM_SCHEMA_V1, "function": "tensor_program",
            "arguments": arguments, "statements": rows, "outputs": outputs}


def dump_reconstructed_tensor_mlx_program_v1(program: BoundTensorProgramV1) -> bytes:
    return json.dumps(reconstruct_tensor_mlx_program_v1(program), ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def _expr(value: dict[str, object]) -> str:
    if "ref" in value:
        return str(value["ref"])
    literal = value["literal"]
    if literal == "mx.float32":
        return "mx.float32"
    if type(literal) is str:
        return literal
    return repr(literal)


def render_reconstructed_tensor_mlx_source_v1(program: BoundTensorProgramV1) -> bytes:
    plan = reconstruct_tensor_mlx_program_v1(program)
    args = ", ".join(x["name"] for x in plan["arguments"])
    lines = ["import mlx.core as mx", "", f"def tensor_program({args}):"]
    for row in plan["statements"]:
        positional = [_expr(x) for x in row["args"]]
        keywords = [f"{key}={_expr(value)}" for key, value in row["keywords"]]
        lines.append(f"    {row['target']} = {row['function']}({', '.join(positional + keywords)})")
    lines.append(f"    return ({', '.join(plan['outputs'])},)")
    return ("\n".join(lines) + "\n").encode("ascii")


def _decode_literal(node: ast.AST) -> object:
    if isinstance(node, ast.Constant) and type(node.value) is float:
        # Declarative scalar F32 constants retain their canonical decimal spelling.
        return repr(node.value)
    if isinstance(node, ast.Constant) and type(node.value) in (str, int, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float):
        return -node.operand.value
    if isinstance(node, ast.Tuple) and isinstance(node.ctx, ast.Load):
        # JSON plans represent tuples as arrays; normalize before comparison.
        return [_decode_literal(x) for x in node.elts]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "mx" and node.attr == "float32":
        return "mx.float32"
    raise TensorMLXInspectionErrorV1("unsupported literal or dtype expression")


def _decode_expr(node: ast.AST) -> object:
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        return {"ref": node.id}
    return {"literal": _decode_literal(node)}


def _freeze_expr(value: dict[str, object]) -> TensorMLXInspectedOperandV1:
    kind = "ref" if "ref" in value else "literal"
    item = value[kind]
    if type(item) is list:
        item = tuple(item)
    return TensorMLXInspectedOperandV1(kind, item)


def inspect_tensor_mlx_source_v1(source: object, program: object,
                                 declarative_program_bytes: object) -> TensorMLXSourceInspectionV1:
    """Parse every node and require exact source/plan/semantic agreement."""
    try:
        if type(source) is not bytes or not source or len(source) > SOURCE_LIMIT_V1:
            raise TensorMLXInspectionErrorV1("source must be nonempty exact bytes within 1 MiB")
        if b"\r" in source or not source.endswith(b"\n"):
            raise TensorMLXInspectionErrorV1("source must use canonical LF endings")
        text = source.decode("ascii")
        if type(program) is not BoundTensorProgramV1 or type(declarative_program_bytes) is not bytes:
            raise TensorMLXInspectionErrorV1("program inputs must have exact types")
        expected_plan_bytes = dump_reconstructed_tensor_mlx_program_v1(program)
        if declarative_program_bytes != expected_plan_bytes:
            raise TensorMLXInspectionErrorV1("declarative plan does not match bound semantic expansion")
        expected_source = render_reconstructed_tensor_mlx_source_v1(program)
        tree = ast.parse(text, mode="exec")
        # Do not use ast.walk: CPython lazily imports collections in that helper.
        # A private iterative walk keeps inspection import-free under sentinels.
        pending = [tree]
        covered = []
        while pending:
            node = pending.pop()
            covered.append(node)
            if len(covered) > NODE_LIMIT_V1:
                raise TensorMLXInspectionErrorV1("AST exceeds 100000 nodes")
            pending.extend(reversed(tuple(ast.iter_child_nodes(node))))
        nodes = tuple(covered)
        if len(tree.body) != 2 or not isinstance(tree.body[0], ast.Import) or not isinstance(tree.body[1], ast.FunctionDef):
            raise TensorMLXInspectionErrorV1("module must contain exactly one import and one function")
        imp = tree.body[0]
        if len(imp.names) != 1 or imp.names[0].name != "mlx.core" or imp.names[0].asname != "mx":
            raise TensorMLXInspectionErrorV1("import must be exactly import mlx.core as mx")
        fn = tree.body[1]
        if fn.name != "tensor_program" or fn.decorator_list or fn.returns is not None or fn.type_comment is not None:
            raise TensorMLXInspectionErrorV1("function declaration is not exact")
        a = fn.args
        if a.posonlyargs or a.vararg or a.kwonlyargs or a.kwarg or a.defaults or a.kw_defaults:
            raise TensorMLXInspectionErrorV1("function requires fixed positional arguments only")
        arguments = tuple(x.arg for x in a.args)
        expected_plan = json.loads(expected_plan_bytes)
        if arguments != tuple(x["name"] for x in expected_plan["arguments"]):
            raise TensorMLXInspectionErrorV1("function arguments mismatch canonical declarations")
        if not fn.body or not isinstance(fn.body[-1], ast.Return):
            raise TensorMLXInspectionErrorV1("function requires one final tuple return")
        inspected = []
        actual_rows = []
        allowed_functions = {row["function"] for row in expected_plan["statements"]}
        for statement in fn.body[:-1]:
            if not isinstance(statement, ast.Assign) or len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name) or not isinstance(statement.value, ast.Call):
                raise TensorMLXInspectionErrorV1("every operation must be one simple assignment/call")
            call = statement.value
            if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name) or call.func.value.id != "mx":
                raise TensorMLXInspectionErrorV1("calls must target the mx namespace")
            function = "mx." + call.func.attr
            if function not in allowed_functions or any(keyword.arg is None for keyword in call.keywords):
                raise TensorMLXInspectionErrorV1("call target or keyword is outside closed grammar")
            operands = tuple(_decode_expr(x) for x in call.args)
            keywords = tuple((x.arg, _decode_expr(x.value)) for x in call.keywords)
            dependencies = tuple(x["ref"] for x in operands if "ref" in x) + tuple(
                value["ref"] for _, value in keywords if "ref" in value)
            actual_rows.append({"target": statement.targets[0].id, "function": function,
                                "args": list(operands),
                                "keywords": [[key, value] for key, value in keywords]})
            inspected.append(TensorMLXInspectedStatementV1(
                statement.targets[0].id, function,
                tuple(_freeze_expr(x) for x in operands),
                tuple((key, _freeze_expr(value)) for key, value in keywords),
                dependencies))
        returned = fn.body[-1].value
        if not isinstance(returned, ast.Tuple) or not isinstance(returned.ctx, ast.Load) or any(not isinstance(x, ast.Name) for x in returned.elts):
            raise TensorMLXInspectionErrorV1("return must be one ordered tuple of names")
        outputs = tuple(x.id for x in returned.elts)
        if outputs != tuple(expected_plan["outputs"]):
            raise TensorMLXInspectionErrorV1("return tuple mismatches program outputs")
        expected_rows = expected_plan["statements"]
        comparable = [{key: row[key] for key in ("target", "function", "args", "keywords")} for row in expected_rows]
        if actual_rows != comparable:
            raise TensorMLXInspectionErrorV1("AST statements do not match semantic expansion")
        # Comments are absent from the AST. Exact independently rendered bytes are
        # therefore checked only after every AST node and semantic row was walked.
        if source != expected_source:
            raise TensorMLXInspectionErrorV1("source is noncanonical or does not match semantic expansion")
        graph = tuple((x.target, x.dependencies) for x in inspected)
        return TensorMLXSourceInspectionV1(
            INSPECTION_SCHEMA_V1, hashlib.sha256(source).hexdigest(),
            hashlib.sha256(declarative_program_bytes).hexdigest(), len(nodes),
            "import mlx.core as mx", "tensor_program", arguments, tuple(inspected), graph,
            outputs, True, True, True, INSPECTOR_IDENTITY_V1)
    except TensorMLXInspectionErrorV1:
        raise
    except Exception as exc:
        raise TensorMLXInspectionErrorV1(f"source inspection failed closed: {type(exc).__name__}") from None


__all__ = (
    "INSPECTION_SCHEMA_V1", "INSPECTOR_IDENTITY_V1", "NODE_LIMIT_V1", "PROGRAM_SCHEMA_V1",
    "SOURCE_LIMIT_V1", "TensorMLXInspectedOperandV1", "TensorMLXInspectedStatementV1", "TensorMLXInspectionErrorV1",
    "TensorMLXSourceInspectionV1", "dump_reconstructed_tensor_mlx_program_v1",
    "inspect_tensor_mlx_source_v1", "reconstruct_tensor_mlx_program_v1",
    "render_reconstructed_tensor_mlx_source_v1",
)
