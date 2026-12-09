"""Validate bot programs and provide the operations used by their compiled code."""

import ast
import operator
from itertools import islice

MAX_SOURCE_BYTES = 32 * 1024
MAX_NODES = 2048
MAX_SEQUENCE = 1024 * 1024
MAX_INT_BITS = 4096
PARAMETERS = ("me", "opp", "sim", "rng")
CONTEXT_PARAMETERS = (*PARAMETERS, "ctx")
SIGNATURES = "decide(me, opp, sim, rng) or decide(me, opp, sim, rng, ctx)"
ANNOTATIONS = {"str", "int", "bool", "float", "None"}
TYPES = {item.__name__: item for item in (str, int, float, bool, list, tuple, dict, range)}
RNG_METHODS = {"random", "randint", "randrange", "choice", "uniform"}
METHODS = {
    str: {
        "startswith",
        "endswith",
        "find",
        "rfind",
        "count",
        "index",
        "rindex",
        "strip",
        "lstrip",
        "rstrip",
        "split",
        "rsplit",
        "splitlines",
        "partition",
        "rpartition",
        "lower",
        "upper",
        "casefold",
    },
    list: {"append", "count", "index"},
    tuple: {"count", "index"},
    dict: {"get"},
}
SAFE_NODES = {
    ast.Assign,
    ast.AugAssign,
    ast.Return,
    ast.Expr,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Assert,
    ast.Name,
    ast.Constant,
    ast.IfExp,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.Load,
    ast.Store,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
}


class RejectedSource(ValueError):
    """The source is outside the bot language."""


def source_fits(source: str) -> bool:
    if len(source) > MAX_SOURCE_BYTES:
        return False
    try:
        return len(source.encode()) <= MAX_SOURCE_BYTES
    except UnicodeEncodeError:
        return False


def _bounded(value):
    if type(value) is int and value.bit_length() > MAX_INT_BITS:
        raise MemoryError("integer exceeds bot size limit")
    if type(value) in (str, list, tuple) and len(value) > MAX_SEQUENCE:
        raise MemoryError("sequence exceeds bot size limit")
    return value


def _binary(op, left, right, *, inplace=False):
    if inplace and op == "Add" and type(left) is list and type(right) is not list:
        raise TypeError("in-place list concatenation requires another list")
    if (
        op == "Add"
        and type(left) in (str, list, tuple)
        and type(right) is type(left)
        and len(left) + len(right) > MAX_SEQUENCE
    ):
        raise MemoryError("concatenation exceeds bot size limit")
    if op == "Mult":
        if type(left) in (int, bool):
            count, sequence = left, right
        else:
            count, sequence = right, left
        if (
            type(count) in (int, bool)
            and type(sequence) in (str, list, tuple)
            and count > 0
            and count * len(sequence) > MAX_SEQUENCE
        ):
            raise MemoryError("repetition exceeds bot size limit")
    if op == "Mod" and type(left) is str:
        raise TypeError("percent-style string formatting is unavailable")
    operation = _INPLACE[op] if inplace else _OPERATORS[op]
    return _bounded(operation(left, right))


_OPERATORS = {
    "Add": operator.add,
    "Sub": operator.sub,
    "Mult": operator.mul,
    "Div": operator.truediv,
    "FloorDiv": operator.floordiv,
    "Mod": operator.mod,
}
_INPLACE = {
    "Add": operator.iadd,
    "Sub": operator.isub,
    "Mult": operator.imul,
    "Div": operator.itruediv,
    "FloorDiv": operator.ifloordiv,
    "Mod": operator.imod,
}


def _method(receiver, name, *args, **kwargs):
    if name not in METHODS.get(type(receiver), ()):
        raise TypeError(f"method {name} is unavailable for this value")
    if type(receiver) is list and name == "append" and len(receiver) >= MAX_SEQUENCE:
        raise MemoryError("list exceeds bot size limit")
    if name in {"split", "rsplit", "splitlines"} and len(receiver) > MAX_SOURCE_BYTES:
        raise MemoryError("string exceeds split size limit")
    return _bounded(getattr(receiver, name)(*args, **kwargs))


def _sort(values, *, reverse=False):
    items = list(islice(values, MAX_SEQUENCE + 1))
    return sorted(_bounded(items), reverse=reverse)


def _sum(values, start=0):
    if type(start) not in (int, float, bool):
        raise TypeError("sum accepts numbers")

    def numbers(items):
        for item in items:
            if type(item) not in (int, float, bool):
                raise TypeError("sum accepts numbers")
            yield item

    return _bounded(sum(numbers(values), start))


def _str(value=""):
    if type(value) not in (str, int, bool, float, type(None)):
        raise TypeError("str accepts scalar values")
    return str(value)


def _int(value=0, /, *args):
    return _bounded(int(value, *args))


BUILTINS = {
    "len": len,
    "range": range,
    "min": min,
    "max": max,
    "abs": abs,
    "sum": _sum,
    "any": any,
    "all": all,
    "sorted": _sort,
    "enumerate": enumerate,
    "zip": zip,
    "str": _str,
    "int": _int,
    "bool": bool,
    "float": float,
    "isinstance": isinstance,
}


def _reject(node, detail):
    raise RejectedSource(f"line {getattr(node, 'lineno', 1)}: {detail}")


class _Validator(ast.NodeVisitor):
    def __init__(self, names):
        self.names = names

    def generic_visit(self, node):
        if type(node) not in SAFE_NODES:
            _reject(node, f"{type(node).__name__} is not allowed")
        super().generic_visit(node)

    def visit_Name(self, node):
        if node.id.startswith("_") or node.id not in self.names:
            _reject(node, f"name {node.id} is not allowed")
        if isinstance(node.ctx, ast.Store) and node.id in PARAMETERS:
            _reject(node, f"parameter {node.id} cannot be rebound")

    def visit_Attribute(self, node):
        _reject(node, f"attribute {node.attr} is not allowed as a value")

    def visit_Constant(self, node):
        if type(node.value) not in (str, int, bool, float, type(None)):
            _reject(node, "literal type is not allowed")
        try:
            _bounded(node.value)
        except MemoryError:
            _reject(node, "literal exceeds bot size limit")

    def visit_Call(self, node):
        target = node.func
        if isinstance(target, ast.Name):
            if target.id not in BUILTINS and target.id != "sim":
                _reject(target, f"call to {target.id} is not allowed")
        elif isinstance(target, ast.Attribute):
            if isinstance(target.value, ast.Name) and target.value.id == "rng":
                allowed = target.attr in RNG_METHODS
            else:
                allowed = any(target.attr in methods for methods in METHODS.values())
                self.visit(target.value)
            if not allowed:
                _reject(target, f"method {target.attr} is not allowed")
        else:
            _reject(target, f"call target {type(target).__name__} is not allowed")

        if isinstance(target, ast.Name) and target.id == "isinstance":
            if len(node.args) != 2 or node.keywords:
                _reject(node, "isinstance requires a value and a supported type")
            self.visit(node.args[0])
            self._visit_type(node.args[1])
            return
        for arg in node.args:
            self.visit(arg)
        for keyword in node.keywords:
            if keyword.arg is None:
                _reject(keyword, "keyword unpacking is not allowed")
            self.visit(keyword.value)

    def _visit_type(self, node):
        if isinstance(node, ast.Tuple):
            for item in node.elts:
                self._visit_type(item)
        elif not isinstance(node, ast.Name) or node.id not in TYPES:
            _reject(node, "isinstance type is not allowed")

    def visit_AugAssign(self, node):
        if not isinstance(node.target, ast.Name):
            _reject(node, "augmented assignment requires a local name")
        self.generic_visit(node)

    def visit_Dict(self, node):
        if None in node.keys:
            _reject(node, "dictionary unpacking is not allowed")
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if isinstance(node.ctx, ast.Store) and not isinstance(node.slice, (ast.Name, ast.Constant)):
            _reject(node, "indexed assignment requires a single index")
        self.generic_visit(node)

    def visit_Compare(self, node):
        for left, op, right in zip([node.left, *node.comparators], node.ops, node.comparators):
            if isinstance(op, (ast.Is, ast.IsNot)) and not any(
                isinstance(value, ast.Constant) and value.value is None for value in (left, right)
            ):
                _reject(node, "is and is not require None")
        self.generic_visit(node)


def parse_bot(source: str) -> tuple[ast.Module, set[str]]:
    if not source_fits(source):
        raise RejectedSource(f"source must be UTF-8 and at most {MAX_SOURCE_BYTES} bytes")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise RejectedSource(f"line {exc.lineno or 1}: {exc.msg}") from None
    except (RecursionError, ValueError):
        raise RejectedSource("source could not be parsed") from None

    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise RejectedSource(f"source exceeds {MAX_NODES} AST nodes")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise RejectedSource(f"expected one top-level function: {SIGNATURES}")
    function = tree.body[0]
    args = function.args
    parameters = tuple(arg.arg for arg in args.args)
    if (
        function.name != "decide"
        or parameters not in (PARAMETERS, CONTEXT_PARAMETERS)
        or args.posonlyargs
        or args.kwonlyargs
        or args.vararg
        or args.kwarg
        or args.defaults
        or function.decorator_list
        or function.type_params
    ):
        _reject(function, f"expected undecorated {SIGNATURES}")
    for annotation in [function.returns, *(arg.annotation for arg in args.args)]:
        if annotation is not None and not (
            isinstance(annotation, ast.Name)
            and annotation.id in ANNOTATIONS
            or isinstance(annotation, ast.Constant)
            and type(annotation.value) is str
        ):
            _reject(annotation, "annotation is not allowed")

    locals_ = {
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    for name in sorted(locals_ & (BUILTINS.keys() | TYPES.keys() | {"decide", *parameters})):
        _reject(function, f"reserved name {name} cannot be rebound")
    values = set(parameters) - {"sim", "rng"}
    validator = _Validator(values | locals_)
    try:
        for statement in function.body:
            validator.visit(statement)
    except RecursionError:
        raise RejectedSource("source is nested too deeply") from None
    return tree, locals_


class _Lower(ast.NodeTransformer):
    """Route growth operations and every public method call through typed guards."""

    @staticmethod
    def _call(name, args, keywords=()):
        return ast.Call(ast.Name(name, ast.Load()), args, list(keywords))

    def visit_BinOp(self, node):
        self.generic_visit(node)
        return ast.copy_location(
            self._call("_binary", [ast.Constant(type(node.op).__name__), node.left, node.right]),
            node,
        )

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        value = self._call(
            "_binary",
            [
                ast.Constant(type(node.op).__name__),
                ast.Name(node.target.id, ast.Load()),
                node.value,
            ],
            [ast.keyword("inplace", ast.Constant(True))],
        )
        return ast.copy_location(ast.Assign([node.target], value), node)

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute):
            receiver = node.func.value
            name = ast.Constant(node.func.attr)
            if isinstance(receiver, ast.Name) and receiver.id == "rng":
                return ast.copy_location(
                    self._call("_rng", [name, *node.args], node.keywords), node
                )
            return ast.copy_location(
                self._call("_method", [receiver, name, *node.args], node.keywords), node
            )
        if node.func.id == "isinstance":

            def lower_type(value):
                if isinstance(value, ast.Tuple):
                    return ast.Tuple([lower_type(item) for item in value.elts], ast.Load())
                return ast.Subscript(
                    ast.Name("_types", ast.Load()), ast.Constant(value.id), ast.Load()
                )

            node.args[1] = lower_type(node.args[1])
        return node


def compile_bot(source: str):
    tree, _ = parse_bot(source)
    func = tree.body[0]
    func.returns = None
    for arg in func.args.args:
        arg.annotation = None
    try:
        return compile(
            ast.fix_missing_locations(_Lower().visit(tree)),
            "<bot>",
            "exec",
            dont_inherit=True,
            optimize=0,
        )
    except (SyntaxError, RecursionError):
        raise RejectedSource("invalid statement structure") from None


def load_bot(code, rng):
    def rng_call(name, *args, **kwargs):
        return getattr(rng, name)(*args, **kwargs)

    namespace = {
        "__builtins__": BUILTINS,
        "_method": _method,
        "_binary": _binary,
        "_rng": rng_call,
        "_types": TYPES,
    }
    # compile_bot supplies the validated and lowered function definition.
    exec(code, namespace)  # noqa: S102
    return namespace["decide"]


def validate_source(source: str) -> None:
    """Raise RejectedSource if the program cannot run in the bot language."""
    if type(source) is not str:
        raise RejectedSource("source must be a string")
    compile_bot(source)
