"""Bounded Hybrid-C TypedIR external seam (not package-facade exported)."""
from ._ir_dump import dump_module
from ._ir_lowering import lower_module
from ._ir_poc0_adapter import compile_ir_kernel
from ._ir_validation import validate_module

__all__ = ("lower_module", "validate_module", "dump_module", "compile_ir_kernel")
