"""Lower the private exclusive/inclusive Scan-v1 syntax tracer to TypedIR."""
from __future__ import annotations

import re

from ._ir_builder import DeterministicBuilder
from ._ir_model import (
    AccessMode,
    ComputeProtocol,
    Effect,
    Entry,
    IRModule,
    Origin,
    OriginKind,
    ResourceDecl,
    ResourceKind,
    ScanIdentity,
    ScanInitialization,
    ScanMode,
    ScanOperator,
    ScanOrder,
    ScanOverflow,
    ScanRegion,
    ScanScope,
    Stage,
    SymbolDecl,
    SymbolKind,
    U32,
    ValueRef,
    buffer_type,
)
from .scan_frontend import ScanEntry, ScanField, ScanParameter, ScanStatement, ScanSyntax


_PROFILE = ("poc0", "scan_region_u32_add_v1")


class ScanLoweringError(ValueError):
    pass


def _stable_source_id(value: object) -> bool:
    return (type(value) is str and bool(value) and "\x00" not in value
            and not value.startswith(("/", "\\"))
            and re.match(r"^[A-Za-z]:", value) is None
            and ".." not in re.split(r"[/\\]+", value))


def _plausible_syntax(syntax: ScanSyntax) -> bool:
    if (type(syntax.profile) is not tuple or syntax.profile != _PROFILE or
            not _stable_source_id(syntax.source_id) or type(syntax.fields) is not tuple or
            len(syntax.fields) != 2 or type(syntax.entries) is not tuple or len(syntax.entries) != 1):
        return False
    first, second = syntax.fields
    if (type(first) is not ScanField or type(second) is not ScanField or
            re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", first.name) is None or
            re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", second.name) is None or
            first.name == second.name or type(first.line) is not int or first.line != 1 or
            type(second.line) is not int or second.line <= first.line):
        return False
    entry = syntax.entries[0]
    if (type(entry) is not ScanEntry or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry.name) is None or
            type(entry.line) is not int or entry.line <= second.line or
            type(entry.parameters) is not tuple or len(entry.parameters) != 1 or
            type(entry.statement) is not ScanStatement):
        return False
    parameter = entry.parameters[0]
    statement = entry.statement
    declared = {first.name, second.name}
    return (
        type(parameter) is ScanParameter and
        re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", parameter.name) is not None and
        parameter.type == "u32" and
        type(statement.line) is int and statement.line > entry.line and
        statement.mode in ("exclusive", "inclusive") and
        statement.input_name in declared and statement.output_name in declared and
        statement.input_name != statement.output_name and
        statement.count_name == parameter.name and statement.operator == "add" and
        statement.type == "u32" and statement.identity == "0u" and
        statement.scope == "dispatch" and statement.order == "forward" and
        statement.initialization == "identity"
    )


def lower_scan_module(syntax: ScanSyntax) -> IRModule:
    """Lower the exact Scan-v1 tracer without AST or compatibility fallback."""
    if type(syntax) is not ScanSyntax:
        raise TypeError("lower_scan_module requires an exact ScanSyntax")
    if not _plausible_syntax(syntax):
        raise ScanLoweringError("unsupported Scan-v1 syntax contract")

    def origin(line: int) -> Origin:
        return Origin(OriginKind.SOURCE, syntax.source_id, line, None)

    builder = DeterministicBuilder(origin(1))
    resources = tuple(
        ResourceDecl(builder.resource_id(), field.name, buffer_type(U32), ResourceKind.FIELD,
                     origin(field.line))
        for field in syntax.fields
    )
    by_name = {resource.display_name: resource for resource in resources}
    entry_syntax = syntax.entries[0]
    statement = entry_syntax.statement
    entry_scope = builder.scope_id(None)
    parameter_syntax = entry_syntax.parameters[0]
    parameter = SymbolDecl(builder.symbol_id(), parameter_syntax.name, U32,
                           SymbolKind.PARAMETER, entry_scope, origin(entry_syntax.line))
    region_id = builder.node_id()
    count = ValueRef(builder.node_id(), U32, origin(statement.line), parameter.id)
    input_resource = by_name[statement.input_name].id
    output_resource = by_name[statement.output_name].id
    effects = (
        Effect(input_resource, AccessMode.READ),
        Effect(output_resource, AccessMode.WRITE),
    )
    resource_order = (input_resource, output_resource)
    region = ScanRegion(
        region_id,
        origin(statement.line),
        entry_scope,
        input_resource,
        output_resource,
        count,
        U32,
        ScanMode(statement.mode),
        ScanOperator.ADD,
        ScanIdentity(U32, "0"),
        ScanScope.DISPATCH,
        ScanOrder.FORWARD,
        ScanInitialization.IDENTITY,
        ScanOverflow.WRAP_U32,
        effects,
        resource_order,
    )
    entry = Entry(
        builder.entry_id(), entry_syntax.name, Stage.COMPUTE, entry_scope, (parameter,),
        (region,), effects, resource_order, ComputeProtocol(parameter.id, (64, 1, 1)),
        origin(entry_syntax.line),
    )
    return IRModule(resources, (), (entry,), tuple(builder.scopes), syntax.source_id,
                    origin(1), _PROFILE)


__all__ = ("ScanLoweringError", "lower_scan_module")
