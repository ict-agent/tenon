"""TileLang-style alias for Tenon TLE/TIRx extension primitives."""

from .tlx import (
    EpilogueSpec,
    GroupedOffsetsSpec,
    ImplicitConvMapSpec,
    RecurrenceSpec,
    StructureSpec,
    epilogue,
    grouped_offsets,
    implicit_conv_map,
    recurrence,
    structure,
)

__all__ = [
    "StructureSpec",
    "RecurrenceSpec",
    "GroupedOffsetsSpec",
    "EpilogueSpec",
    "ImplicitConvMapSpec",
    "structure",
    "recurrence",
    "grouped_offsets",
    "epilogue",
    "implicit_conv_map",
]
