"""Lower the private fixed Compact-v1 syntax tracer to TypedIR."""
from __future__ import annotations

from ._ir_builder import DeterministicBuilder
from ._ir_model import (
    AccessMode, CompactOrder, CompactPredicate, CompactRegion, CompactScope,
    ComputeProtocol, Effect, Entry, IRModule, Origin, OriginKind, ResourceDecl,
    ResourceKind, Stage, SymbolDecl, SymbolKind, U32, ValueRef, buffer_type,
)
from .compact_frontend import (
    CompactEntry, CompactField, CompactParameter, CompactStatement, CompactSyntax,
)

_PROFILE = ("poc0", "compact_region_u32_nonzero_v1")
_NAMES = ("candidate_cell_ids", "occupancy", "active_cell_ids", "active_count")


class CompactLoweringError(ValueError):
    pass


def lower_compact_module(syntax: CompactSyntax) -> IRModule:
    """Lower only the exact parser-produced canonical Compact-v1 graph."""
    if type(syntax) is not CompactSyntax:
        raise TypeError("lower_compact_module requires an exact CompactSyntax")
    if (type(syntax.profile) is not tuple or syntax.profile != _PROFILE or
            type(syntax.source_id) is not str or not syntax.source_id or "\x00" in syntax.source_id or
            syntax.source_id.startswith(("/", "\\")) or
            (len(syntax.source_id) >= 2 and syntax.source_id[0].isalpha() and
             syntax.source_id[1] == ":") or
            ".." in syntax.source_id.replace("\\", "/").split("/") or
            type(syntax.fields) is not tuple or len(syntax.fields) != 4 or
            any(type(field) is not CompactField for field in syntax.fields) or
            tuple(field.name for field in syntax.fields) != _NAMES or
            tuple(field.line for field in syntax.fields) != (1, 2, 3, 4) or
            type(syntax.entries) is not tuple or len(syntax.entries) != 1 or
            type(syntax.entries[0]) is not CompactEntry or
            syntax.entries[0].name != "fmm_leaf_active_cells_compact_v1" or
            syntax.entries[0].line != 6 or
            type(syntax.entries[0].parameters) is not tuple or
            len(syntax.entries[0].parameters) != 1 or
            type(syntax.entries[0].parameters[0]) is not CompactParameter or
            (syntax.entries[0].parameters[0].name, syntax.entries[0].parameters[0].type) !=
            ("count", "u32") or
            type(syntax.entries[0].statement) is not CompactStatement or
            syntax.entries[0].statement.line != 7):
        raise CompactLoweringError("unsupported Compact-v1 syntax contract")
    statement = syntax.entries[0].statement
    if ((statement.input_name, statement.selector_name, statement.output_name,
         statement.result_count_name, statement.count_name, statement.type,
         statement.predicate, statement.scope, statement.order) !=
            ("candidate_cell_ids", "occupancy", "active_cell_ids", "active_count",
             "count", "u32", "nonzero_u32", "dispatch", "source")):
        raise CompactLoweringError("unsupported Compact-v1 statement contract")

    def origin(line: int) -> Origin:
        return Origin(OriginKind.SOURCE, syntax.source_id, line, None)

    builder = DeterministicBuilder(origin(syntax.fields[0].line))
    resources = tuple(
        ResourceDecl(builder.resource_id(), field.name, buffer_type(U32), ResourceKind.FIELD,
                     origin(field.line))
        for field in syntax.fields
    )
    scope = builder.scope_id(None)
    parameter = SymbolDecl(builder.symbol_id(), "count", U32, SymbolKind.PARAMETER, scope,
                           origin(syntax.entries[0].line))
    region_id = builder.node_id()
    count = ValueRef(builder.node_id(), U32, origin(statement.line), parameter.id)
    effects = (
        Effect(resources[0].id, AccessMode.READ),
        Effect(resources[1].id, AccessMode.READ),
        Effect(resources[2].id, AccessMode.WRITE),
        Effect(resources[3].id, AccessMode.WRITE),
    )
    order = tuple(resource.id for resource in resources)
    region = CompactRegion(
        region_id, origin(statement.line), scope,
        resources[0].id, resources[1].id, resources[2].id, resources[3].id,
        count, U32, U32, CompactPredicate.NONZERO_U32, CompactScope.DISPATCH,
        CompactOrder.SOURCE, effects, order,
    )
    entry = Entry(
        builder.entry_id(), syntax.entries[0].name, Stage.COMPUTE, scope, (parameter,),
        (region,), effects, order, ComputeProtocol(parameter.id, (64, 1, 1)),
        origin(syntax.entries[0].line),
    )
    return IRModule(resources, (), (entry,), tuple(builder.scopes), syntax.source_id,
                    origin(syntax.fields[0].line), _PROFILE)


__all__ = ("CompactLoweringError", "lower_compact_module")
