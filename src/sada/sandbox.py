from __future__ import annotations

import ast
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Tuple
import numpy as np

from sada.types import ScannerSpec


EVOLVE_START = "# EVOLVE-BLOCK-START"
EVOLVE_END = "# EVOLVE-BLOCK-END"

ALLOWED_IMPORTS = {"math", "numpy", "np"}
FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "breakpoint", "input", "os", "sys", "subprocess", "socket",
    "pathlib", "shutil", "ctypes",
}

SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "float": float, "int": int, "bool": bool, "round": round,
    "range": range, "enumerate": enumerate, "zip": zip,
    "list": list, "tuple": tuple, "dict": dict, "set": set, "sorted": sorted,
    "all": all, "any": any, "True": True, "False": False, "None": None,
}


class SandboxError(ValueError):
    """Raised when a candidate pulse sequence designer fails AST safety or structural checks."""


@dataclass
class CompiledDesigner:
    designer_fn: Callable[[ScannerSpec], Tuple[Any, Any, Any, Any]]
    evolve_block: str
    full_source: str
    ast_complexity: int
    evolve_loc: int
    code_sha256: str


def extract_evolve_block(source: str) -> str:
    if EVOLVE_START in source and EVOLVE_END in source:
        start_idx = source.index(EVOLVE_START) + len(EVOLVE_START)
        end_idx = source.index(EVOLVE_END, start_idx)
        return source[start_idx:end_idx].strip()
    return source.strip()


def replace_evolve_block(skeleton_source: str, new_block: str) -> str:
    if EVOLVE_START not in skeleton_source or EVOLVE_END not in skeleton_source:
        raise SandboxError("Skeleton source is missing # EVOLVE-BLOCK-START / # EVOLVE-BLOCK-END markers.")
    s_idx = skeleton_source.index(EVOLVE_START) + len(EVOLVE_START)
    e_idx = skeleton_source.index(EVOLVE_END, s_idx)
    return (
        skeleton_source[:s_idx]
        + "\n"
        + new_block.strip()
        + "\n"
        + skeleton_source[e_idx:]
    )


def _compute_ast_metrics(tree: ast.AST, block: str) -> Tuple[int, int]:
    branch_nodes = (ast.If, ast.For, ast.While, ast.IfExp, ast.BoolOp, ast.Compare, ast.Try)
    branches = sum(1 for n in ast.walk(tree) if isinstance(n, branch_nodes))
    total_stmts = sum(1 for n in ast.walk(tree) if isinstance(n, ast.stmt))
    complexity = 1 + branches + max(0, total_stmts // 3)
    loc = sum(1 for line in block.splitlines() if line.strip() and not line.strip().startswith("#"))
    return int(complexity), int(loc)


def validate_designer_ast(source: str) -> Tuple[ast.AST, int, int]:
    block = extract_evolve_block(source)
    if not block:
        raise SandboxError("Empty pulse-sequence block.")
    if len(block) > 14000:
        raise SandboxError("Sequence block exceeds maximum allowed size (14,000 chars).")

    try:
        tree = ast.parse(block)
    except SyntaxError as exc:
        raise SandboxError(f"SyntaxError in candidate designer: {exc}") from exc

    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "design_sequence":
            has_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_IMPORTS:
                    raise SandboxError(f"Forbidden import '{alias.name}' in sequence block.")
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if root_pkg not in ALLOWED_IMPORTS:
                raise SandboxError(f"Forbidden import-from '{node.module}' in sequence block.")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or (node.id.startswith("__") and node.id.endswith("__")):
                raise SandboxError(f"Forbidden identifier '{node.id}' in sequence block.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise SandboxError(f"Forbidden dunder attribute access '.{node.attr}' in sequence block.")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.Global, ast.Nonlocal, ast.ClassDef)):
            raise SandboxError(f"Unsupported/disallowed construct '{type(node).__name__}' in sequence block.")

    if not has_fn:
        raise SandboxError("Sequence block must define `def design_sequence(spec): -> (fa_deg, tr_ms, kx, ky)`.")

    complexity, loc = _compute_ast_metrics(tree, block)
    return tree, complexity, loc


def compile_designer_source(source: str) -> CompiledDesigner:
    block = extract_evolve_block(source)
    tree, complexity, loc = validate_designer_ast(source)

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root_pkg = name.split(".")[0]
        if root_pkg == "math":
            return math
        if root_pkg in ("numpy", "np"):
            return np
        raise SandboxError(f"Runtime import '{name}' blocked by sandbox.")

    env_builtins = dict(SAFE_BUILTINS)
    env_builtins["__import__"] = _safe_import
    namespace: Dict[str, object] = {
        "__builtins__": env_builtins,
        "math": math,
        "np": np,
        "numpy": np,
    }

    code_obj = compile(tree, filename="<sada_evolve_block>", mode="exec")
    exec(code_obj, namespace)

    fn = namespace.get("design_sequence")
    if not callable(fn):
        raise SandboxError("Compiled block did not expose a callable `design_sequence`.")

    def wrapped(spec: ScannerSpec) -> Tuple[Any, Any, Any, Any]:
        res = fn(spec)
        if not isinstance(res, (tuple, list)) or len(res) != 4:
            raise SandboxError("`design_sequence(spec)` must return a 4-tuple `(fa_deg, tr_ms, kx, ky)`.")
        return res[0], res[1], res[2], res[3]

    sha = hashlib.sha256(block.encode("utf-8")).hexdigest()
    return CompiledDesigner(
        designer_fn=wrapped,
        evolve_block=block,
        full_source=source,
        ast_complexity=complexity,
        evolve_loc=loc,
        code_sha256=sha,
    )
