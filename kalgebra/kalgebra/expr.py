"""A small immutable integer-expression algebra, also used by CPU codegen."""
from dataclasses import dataclass
import operator

_OPS = {
    "+": operator.add, "-": operator.sub, "*": operator.mul,
    "//": operator.floordiv, "%": operator.mod, "&": operator.and_,
    "|": operator.or_, "^": operator.xor, "<<": operator.lshift,
    ">>": operator.rshift,
}


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "args", tuple(self.args))
        if self.op == "index":
            if self.args:
                raise ValueError("index has no operands")
        elif self.op == "const":
            if len(self.args) != 1 or type(self.args[0]) is not int:
                raise ValueError("integer constant required")
        elif self.op not in _OPS or len(self.args) != 2 or not all(
            isinstance(x, Expr) for x in self.args
        ):
            raise ValueError("invalid integer expression")

    def evaluate(self, i):
        if self.op == "index":
            return i
        if self.op == "const":
            return self.args[0]
        return _OPS[self.op](*(x.evaluate(i) for x in self.args))

    def python(self, var="i"):
        if self.op == "index":
            return var
        if self.op == "const":
            return str(self.args[0])
        a, b = self.args
        return f"({a.python(var)} {self.op} {b.python(var)})"

    def substitute(self, replacement):
        replacement = as_expr(replacement)
        if self.op == "index":
            return replacement
        if self.op == "const":
            return self
        return expression(self.op, *(x.substitute(replacement) for x in self.args))

    def __add__(self, x): return expression("+", self, x)
    def __radd__(self, x): return expression("+", x, self)
    def __sub__(self, x): return expression("-", self, x)
    def __rsub__(self, x): return expression("-", x, self)
    def __mul__(self, x): return expression("*", self, x)
    def __rmul__(self, x): return expression("*", x, self)
    def __floordiv__(self, x): return expression("//", self, x)
    def __rfloordiv__(self, x): return expression("//", x, self)
    def __mod__(self, x): return expression("%", self, x)
    def __rmod__(self, x): return expression("%", x, self)
    def __and__(self, x): return expression("&", self, x)
    def __rand__(self, x): return expression("&", x, self)
    def __or__(self, x): return expression("|", self, x)
    def __ror__(self, x): return expression("|", x, self)
    def __xor__(self, x): return expression("^", self, x)
    def __rxor__(self, x): return expression("^", x, self)
    def __lshift__(self, x): return expression("<<", self, x)
    def __rlshift__(self, x): return expression("<<", x, self)
    def __rshift__(self, x): return expression(">>", self, x)
    def __rrshift__(self, x): return expression(">>", x, self)


def as_expr(value):
    if isinstance(value, Expr):
        return value
    if type(value) is int:
        return Expr("const", (value,))
    raise TypeError("an integer or Expr is required")


def expression(op, a, b):
    a, b = as_expr(a), as_expr(b)
    if a.op == b.op == "const":
        return as_expr(_OPS[op](a.args[0], b.args[0]))
    if b.op == "const":
        v = b.args[0]
        if (op in ("+", "-", "|", "^", "<<", ">>") and v == 0
                or op in ("*", "//") and v == 1):
            return a
        if op in ("*", "&") and v == 0:
            return as_expr(0)
    if a.op == "const" and a.args[0] == 0 and op in ("+", "|", "^"):
        return b
    if op == "^" and a == b:
        return as_expr(0)
    return Expr(op, (a, b))


index = Expr("index")


def coordinate(shape, axis, value=index):
    """Extract an axis from a row-major flat ordinal as an expression."""
    from math import prod
    if not 0 <= axis < len(shape):
        raise ValueError("axis outside shape")
    return (as_expr(value) // prod(shape[axis + 1:])) % shape[axis]
