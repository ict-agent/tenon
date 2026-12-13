"""Error types for the Tenon DSL frontend."""

from __future__ import annotations


class DSLValidationError(ValueError):
    """Raised when a DSL construct violates TenonHL boundary invariants."""


class DSLCompilationError(RuntimeError):
    """Raised when Python AST lowering or MLIR emission fails."""
