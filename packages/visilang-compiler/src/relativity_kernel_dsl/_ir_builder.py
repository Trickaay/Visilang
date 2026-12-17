"""Deterministic allocation helpers for TypedIR lowering."""
from __future__ import annotations

from dataclasses import dataclass, field

from ._ir_model import EntryId, FunctionId, NodeId, ResourceId, ScopeDecl, ScopeId, Origin


@dataclass(slots=True)
class DeterministicBuilder:
    """Module-local monotonic IDs; a builder is deliberately not part of IR."""

    origin: Origin
    _resource: int = 0
    _function: int = 0
    _entry: int = 0
    _symbol: int = 0
    _node: int = 0
    _scope: int = 0
    scopes: list[ScopeDecl] = field(default_factory=list)

    def resource_id(self) -> ResourceId:
        value = ResourceId(f"r{self._resource}")
        self._resource += 1
        return value

    def function_id(self) -> FunctionId:
        value = FunctionId(f"f{self._function}")
        self._function += 1
        return value

    def entry_id(self) -> EntryId:
        value = EntryId(f"e{self._entry}")
        self._entry += 1
        return value

    def symbol_id(self):
        from ._ir_model import SymbolId
        value = SymbolId(f"s{self._symbol}")
        self._symbol += 1
        return value

    def node_id(self) -> NodeId:
        value = NodeId(f"n{self._node}")
        self._node += 1
        return value

    def scope_id(self, parent: ScopeId | None) -> ScopeId:
        value = ScopeId(f"q{self._scope}")
        self._scope += 1
        self.scopes.append(ScopeDecl(value, parent, self.origin))
        return value
