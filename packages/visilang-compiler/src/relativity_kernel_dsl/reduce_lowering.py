"""Lower the bounded Reduce-v1 syntax tracer to backend-neutral TypedIR."""
from __future__ import annotations

import re
from dataclasses import replace

from ._ir_builder import DeterministicBuilder
from ._ir_model import (
    AccessMode,
    Binary,
    Call,
    ComputeProtocol,
    Effect,
    Entry,
    F32,
    Function,
    I32,
    IRModule,
    IRType,
    Load,
    Origin,
    OriginKind,
    ReduceOutput,
    ReduceRegion,
    ReductionIdentity,
    ReductionInitialization,
    ReductionOperator,
    ReductionOrder,
    ReductionScope,
    ReductionSynchronization,
    ResourceDecl,
    ResourceKind,
    Return,
    Stage,
    Swizzle,
    SymbolDecl,
    SymbolKind,
    TypeKind,
    U32,
    VEC2,
    VEC3,
    VEC4,
    ValueRef,
    buffer_type,
)
from .reduce_frontend import (
    ReduceBinary,
    ReduceCall,
    ReduceIdentity as SyntaxIdentity,
    ReduceIndex,
    ReduceMember,
    ReduceName,
    ReduceSyntax,
)


_PROFILE = ("poc0", "reduce_region_unordered_v1")
_TYPES = {"i32": I32, "u32": U32, "f32": F32, "vec2": VEC2, "vec3": VEC3, "vec4": VEC4}
_OPERATORS = {
    "min": ReductionOperator.MIN,
    "max": ReductionOperator.MAX,
    "add": ReductionOperator.ADD,
}


class ReduceLoweringError(ValueError):
    pass


def _stable_source_id(source_id: object) -> bool:
    return (
        type(source_id) is str
        and bool(source_id)
        and "\x00" not in source_id
        and not source_id.startswith(("/", "\\"))
        and re.match(r"^[A-Za-z]:", source_id) is None
        and ".." not in re.split(r"[/\\]+", source_id)
    )


def _type(name: str) -> IRType:
    try:
        return _TYPES[name]
    except KeyError as exc:
        raise ReduceLoweringError(f"unsupported Reduce-v1 type '{name}'") from exc


class _ReduceLowerer:
    def __init__(self, syntax: ReduceSyntax):
        if type(syntax) is not ReduceSyntax:
            raise TypeError("lower_reduce_module requires an exact ReduceSyntax")
        if syntax.profile != _PROFILE:
            raise ReduceLoweringError("unsupported Reduce-v1 capability profile")
        if not _stable_source_id(syntax.source_id):
            raise ValueError("source_id must be a stable non-empty string")
        if len(syntax.entries) != 1:
            raise ReduceLoweringError("Reduce-v1 lowering requires exactly one entry")
        self.syntax = syntax
        self.module_origin = self.origin(1)
        self.builder = DeterministicBuilder(self.module_origin)
        self.resources: list[ResourceDecl] = []
        self.resource_names: dict[str, ResourceDecl] = {}
        self.symbols: dict[str, SymbolDecl] = {}
        self.function_ids = {fn.logical_name: self.builder.function_id() for fn in syntax.functions}
        self.function_returns = {fn.logical_name: _type(fn.return_type) for fn in syntax.functions}
        self.functions: list[Function] = []

    def origin(self, line: int) -> Origin:
        return Origin(OriginKind.SOURCE, self.syntax.source_id, line, None)

    def add_resource(self, name: str, element: IRType, kind: ResourceKind, line: int) -> ResourceDecl:
        if name in self.resource_names:
            raise ReduceLoweringError(f"duplicate resource declaration '{name}'")
        resource = ResourceDecl(
            self.builder.resource_id(),
            name,
            buffer_type(element),
            kind,
            self.origin(line),
        )
        self.resources.append(resource)
        self.resource_names[name] = resource
        return resource

    def lower(self) -> IRModule:
        entry_syntax = self.syntax.entries[0]
        region_syntax = entry_syntax.region
        for field in self.syntax.fields:
            self.add_resource(field.name, _type(field.element_type), ResourceKind.FIELD, field.line)

        for function in self.syntax.functions:
            scope = self.builder.scope_id(None)
            saved_symbols = self.symbols
            self.symbols = {}
            parameters = []
            for parameter in function.parameters:
                symbol = SymbolDecl(self.builder.symbol_id(), parameter.name, _type(parameter.type),
                                    SymbolKind.PARAMETER, scope, self.origin(function.line))
                self.symbols[parameter.name] = symbol; parameters.append(symbol)
            return_id = self.builder.node_id()
            value = self.expression(function.value, self.origin(function.line + 1))
            if value.type != _type(function.return_type):
                raise ReduceLoweringError(f"Reduce helper return type mismatch for '{function.logical_name}'")
            operation = Return(return_id, self.origin(function.line + 1), scope, value, ())
            self.functions.append(Function(self.function_ids[function.logical_name], function.logical_name,
                                           value.type, scope, tuple(parameters), (operation,), (), (),
                                           self.origin(function.line)))
            self.symbols = saved_symbols

        self.finalize_function_summaries()

        # The Slice-1 scalar tracer intentionally has no field declaration. Its
        # sole indexed input is unambiguous and is materialized as an f32 field.
        for clause in region_syntax.clauses:
            for name in self.indexed_bases(clause.value):
                if name not in self.resource_names:
                    if clause.result_type != "f32" or clause.operator != "add":
                        raise ReduceLoweringError(f"undeclared Reduce-v1 input resource '{name}'")
                    self.add_resource(name, F32, ResourceKind.FIELD, clause.line)

        outputs = [
            self.add_resource(clause.logical_name, _type(clause.result_type), ResourceKind.REDUCTION_RESULT, clause.line)
            for clause in region_syntax.clauses
        ]

        entry_scope = self.builder.scope_id(None)
        parameters = []
        for parameter in entry_syntax.parameters:
            if parameter.name in self.symbols:
                raise ReduceLoweringError(f"duplicate parameter '{parameter.name}'")
            symbol = SymbolDecl(
                self.builder.symbol_id(),
                parameter.name,
                _type(parameter.type),
                SymbolKind.PARAMETER,
                entry_scope,
                self.origin(entry_syntax.line),
            )
            self.symbols[parameter.name] = symbol
            parameters.append(symbol)
        count_symbol = self.symbols.get(region_syntax.count.name)
        if count_symbol is None or count_symbol.type not in (I32, U32):
            raise ReduceLoweringError("Reduce-v1 count must be a direct i32/u32 entry parameter")

        body_scope = self.builder.scope_id(entry_scope)
        index_symbol = SymbolDecl(
            self.builder.symbol_id(),
            region_syntax.index_name,
            U32,
            SymbolKind.LOOP_INDEX,
            body_scope,
            self.origin(region_syntax.line),
        )
        self.symbols[region_syntax.index_name] = index_symbol

        region_id = self.builder.node_id()
        count = ValueRef(
            self.builder.node_id(),
            count_symbol.type,
            self.origin(region_syntax.line),
            count_symbol.id,
        )
        reduced_outputs = []
        read_order = []
        for clause, resource in zip(region_syntax.clauses, outputs):
            value = self.expression(clause.value, self.origin(clause.line))
            result_type = _type(clause.result_type)
            if value.type != result_type:
                raise ReduceLoweringError(f"Reduce-v1 value type mismatch for '{clause.logical_name}'")
            for resource_id in self.expression_reads(value):
                if resource_id not in read_order:
                    read_order.append(resource_id)
            identity = self.identity(clause.identity, result_type)
            reduced_outputs.append(
                ReduceOutput(
                    resource.id,
                    result_type,
                    _OPERATORS[clause.operator],
                    identity,
                    value,
                    self.origin(clause.line),
                )
            )

        resource_order = tuple(read_order + [resource.id for resource in outputs])
        effects = tuple(Effect(resource_id, AccessMode.READ) for resource_id in read_order) + tuple(
            Effect(resource.id, AccessMode.READWRITE) for resource in outputs
        )
        region = ReduceRegion(
            region_id,
            self.origin(region_syntax.line),
            entry_scope,
            body_scope,
            index_symbol,
            count,
            tuple(reduced_outputs),
            ReductionScope.DISPATCH,
            ReductionOrder.UNORDERED,
            ReductionInitialization.HOST_PER_DISPATCH,
            ReductionSynchronization.ATOMIC,
            effects,
            resource_order,
        )
        entry = Entry(
            self.builder.entry_id(),
            entry_syntax.logical_name,
            Stage.COMPUTE,
            entry_scope,
            tuple(parameters),
            (region,),
            effects,
            resource_order,
            ComputeProtocol(count_symbol.id, (64, 1, 1)),
            self.origin(entry_syntax.line),
        )
        return IRModule(
            tuple(self.resources),
            tuple(self.functions),
            (entry,),
            tuple(self.builder.scopes),
            self.syntax.source_id,
            self.module_origin,
            _PROFILE,
        )

    @staticmethod
    def indexed_bases(expression: object) -> tuple[str, ...]:
        names = []

        def walk(value: object) -> None:
            if isinstance(value, ReduceIndex) and isinstance(value.base, ReduceName):
                names.append(value.base.name)
                walk(value.index)
            elif isinstance(value, ReduceMember):
                walk(value.base)
            elif isinstance(value, ReduceBinary):
                walk(value.left)
                walk(value.right)

        walk(expression)
        return tuple(dict.fromkeys(names))

    def expression(self, expression: object, origin: Origin):
        node_id = self.builder.node_id()
        if isinstance(expression, ReduceName):
            symbol = self.symbols.get(expression.name)
            if symbol is None:
                raise ReduceLoweringError(f"unknown Reduce-v1 identifier '{expression.name}'")
            return ValueRef(node_id, symbol.type, origin, symbol.id)
        if isinstance(expression, ReduceIndex) and isinstance(expression.base, ReduceName):
            resource = self.resource_names.get(expression.base.name)
            if resource is None:
                raise ReduceLoweringError(f"unknown Reduce-v1 resource '{expression.base.name}'")
            index = self.expression(expression.index, origin)
            if index.type != U32:
                raise ReduceLoweringError("Reduce-v1 resource index must be u32")
            return Load(node_id, resource.type.element, origin, resource.id, index)
        if isinstance(expression, ReduceMember):
            base = self.expression(expression.base, origin)
            if not expression.attr or any(component not in "xyzw" for component in expression.attr):
                raise ReduceLoweringError(f"unsupported Reduce-v1 swizzle '{expression.attr}'")
            result_type = (F32, VEC2, VEC3, VEC4)[len(expression.attr) - 1]
            return Swizzle(node_id, result_type, origin, base, expression.attr)
        if isinstance(expression, ReduceBinary):
            left = self.expression(expression.left, origin)
            right = self.expression(expression.right, origin)
            if left.type == right.type:
                result_type = left.type
            elif left.type.kind in (TypeKind.VEC2, TypeKind.VEC3, TypeKind.VEC4) and right.type == F32:
                result_type = left.type
            else:
                raise ReduceLoweringError("unsupported Reduce-v1 additive operand types")
            return Binary(node_id, result_type, origin, expression.op, left, right)
        if isinstance(expression, ReduceCall):
            function = self.function_ids.get(expression.function)
            if function is None:
                raise ReduceLoweringError(f"unknown Reduce-v1 helper '{expression.function}'")
            arguments = tuple(self.expression(x, origin) for x in expression.arguments)
            return Call(node_id, self.function_returns[expression.function], origin, function, arguments)
        raise ReduceLoweringError(f"unsupported Reduce-v1 expression {type(expression).__name__}")

    def expression_reads(self, expression: object) -> tuple:
        reads = []

        def walk(value: object) -> None:
            if isinstance(value, Load):
                if value.resource not in reads:
                    reads.append(value.resource)
                walk(value.index)
            elif isinstance(value, Binary):
                walk(value.left)
                walk(value.right)
            elif isinstance(value, Swizzle):
                walk(value.base)
            elif isinstance(value, Call):
                for argument in value.arguments: walk(argument)
                function = next((x for x in self.functions if x.id == value.function), None)
                if function is not None:
                    for effect in function.effects:
                        if effect.resource not in reads: reads.append(effect.resource)

        walk(expression)
        return tuple(reads)

    def finalize_function_summaries(self) -> None:
        """Freeze exact transitive read summaries after every helper body exists."""
        functions = {function.id: function for function in self.functions}
        summaries = {}
        visiting = set()

        def summarize(function_id):
            if function_id in summaries:
                return summaries[function_id]
            if function_id in visiting:
                raise ReduceLoweringError("recursive Reduce-v1 helper call graph")
            function = functions.get(function_id)
            if function is None:
                raise ReduceLoweringError(f"unknown Reduce-v1 helper function '{function_id.value}'")
            visiting.add(function_id)
            reads = []

            def walk(value: object) -> None:
                if isinstance(value, Load):
                    if value.resource not in reads:
                        reads.append(value.resource)
                    walk(value.index)
                elif isinstance(value, Binary):
                    walk(value.left)
                    walk(value.right)
                elif isinstance(value, Swizzle):
                    walk(value.base)
                elif isinstance(value, Call):
                    for argument in value.arguments:
                        walk(argument)
                    for resource in summarize(value.function):
                        if resource not in reads:
                            reads.append(resource)

            for operation in function.body:
                if isinstance(operation, Return):
                    walk(operation.value)
            visiting.remove(function_id)
            summaries[function_id] = tuple(reads)
            return summaries[function_id]

        finalized = []
        for function in self.functions:
            effects = tuple(Effect(resource, AccessMode.READ) for resource in summarize(function.id))
            body = tuple(
                replace(operation, effects=effects) if isinstance(operation, Return) else operation
                for operation in function.body
            )
            finalized.append(
                replace(function, body=body, effects=effects, resource_order=tuple(x.resource for x in effects))
            )
        self.functions = finalized

    @staticmethod
    def identity(identity: object, result_type: IRType) -> ReductionIdentity:
        if isinstance(identity, SyntaxIdentity):
            lanes = identity.lanes
        elif type(identity) is str and result_type == F32 and identity in ("+inf", "-inf"):
            lanes = (identity,)
        elif type(identity) is float and identity == 0.0:
            lanes = ("0.0",)
        else:
            raise ReduceLoweringError("unsupported Reduce-v1 identity")
        normalized = tuple("0.0" if lane == "+0.0" else lane for lane in lanes)
        return ReductionIdentity(result_type, normalized)


def lower_reduce_module(syntax: ReduceSyntax) -> IRModule:
    """Lower the accepted scalar-add or scene-bounds Reduce-v1 syntax shape."""

    return _ReduceLowerer(syntax).lower()


__all__ = ("ReduceLoweringError", "lower_reduce_module")
