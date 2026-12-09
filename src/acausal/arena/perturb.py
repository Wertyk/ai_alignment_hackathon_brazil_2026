"""Source transformations for comparing bytewise and behavioral checks."""

import ast
from itertools import count

from ._policy import compile_bot, parse_bot


def perturb_source(source: str) -> str:
    """Rename locals and insert a dead branch while preserving the bot interface."""
    tree, locals_ = parse_bot(source)
    fresh_names = (f"v_{index}" for index in count())
    replacements = {
        name: next(candidate for candidate in fresh_names if candidate not in locals_)
        for name in sorted(locals_)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in replacements:
            node.id = replacements[node.id]
    function = tree.body[0]
    dead_branch = ast.If(test=ast.Constant(False), body=[ast.Pass()], orelse=[])
    function.body.insert(int(ast.get_docstring(function) is not None), dead_branch)
    transformed = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    compile_bot(transformed)
    return transformed
