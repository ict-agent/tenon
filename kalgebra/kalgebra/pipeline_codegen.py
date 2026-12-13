"""Emit standalone load -> native MMA -> store pipelines on CPU."""
from .codegen import generate_python, _check_identifier
from .memory import CopyAtom


def generate_pipeline_python(pipeline, *, function_name="kernel"):
    _check_identifier(function_name)
    # Public names avoid the private helper namespace used by native codegen.
    if function_name == "native_kernel":
        raise ValueError("native_kernel is reserved by pipeline generation")
    lines = [generate_python(pipeline.program, function_name="native_kernel")]

    def emit_copy(atom, name):
        owners = tuple(atom.source.owner.table_values())
        gather = atom.gather
        lines.extend([f"{name}_owners = {owners!r}"])
        if gather.expr is not None:
            expression = gather.expr.python("i")
            lines.extend([f"def {name}_index(i):", f"    return {expression}"])
        else:
            lines.extend([f"{name}_table = {gather.table_values()!r}",
                          f"def {name}_index(i):", f"    return {name}_table[i]"])
        lines.extend([
            f"def {name}(source):",
            f"    if len(source) != {atom.source.slots.size}:",
            "        raise ValueError('Copy source physical size mismatch')",
            f"    _check_representation(source, {name}_owners, {atom.source.logical.size})",
            f"    result = [{atom.padding_value!r}] * {atom.destination.slots.size}",
            f"    for i in range({atom.destination.slots.size}):",
            f"        s = {name}_index(i)",
            "        if s is not None: result[i] = source[s]",
            "    return result", "",
        ])

    emit_copy(pipeline.load_a, "_load_a")
    emit_copy(pipeline.load_b, "_load_b")
    emit_copy(pipeline.store_c, "_store_c")
    emit_copy(CopyAtom.derive(pipeline.store_c.destination, pipeline.program.c,
                              name="initial-C", element_bits=32), "_initial_c")
    lines.extend([
        f"def {function_name}(a, b, c=None):",
        "    initial = None if c is None else _initial_c(c)",
        "    return _store_c(native_kernel(_load_a(a), _load_b(b), initial))", "",
    ])
    return "\n".join(lines)
