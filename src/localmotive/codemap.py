"""A deterministic outline of a project, so an agent does not spend turns rediscovering it.

Every fresh session otherwise begins the same way: list the files, open each one, find the
functions. The outline gives it file names, sizes, classes and function signatures with line
numbers up front, for a fraction of the tokens.
"""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".localmotive", "dist", "build",
              "target", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
_TEXT = {".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".c", ".h", ".cpp", ".hpp", ".java", ".md", ".toml",
         ".json", ".yaml", ".yml", ".sh", ".txt", ".cfg", ".ini", ".sql", ".html", ".css"}
_DEF = re.compile(r"^\s*(?:export\s+)?(?:pub\s+)?(?:async\s+)?(?:function|fn|func|class|struct|enum|trait|impl|interface|type)\s+[\w<>:, ]+")


def _files(root: Path) -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=root, capture_output=True,
                             text=True, timeout=20)
        if out.returncode == 0:
            return sorted(root / f for f in out.stdout.splitlines()
                          if f and not any(p in _SKIP_DIRS for p in Path(f).parts))
    except (OSError, subprocess.SubprocessError):
        pass
    return sorted(p for p in root.rglob("*") if p.is_file() and not any(x in _SKIP_DIRS for x in p.parts))


def _args(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    text = ast.unparse(fn.args)
    return text if len(text) <= 90 else text[:87] + "..."


def _python(path: Path, text: str) -> list[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [f"  (does not parse: line {e.lineno}: {e.msg})"]
    out = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(f"  {node.lineno}: def {node.name}({_args(node)})")
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            out.append(f"  {node.lineno}: class {node.name}" + (f"({bases})" if bases else ""))
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for m in methods[:40]:
                out.append(f"    {m.lineno}: def {m.name}({_args(m)})")
            if len(methods) > 40:
                out.append(f"    ... {len(methods) - 40} more methods")
    return out


def _generic(text: str) -> list[str]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if _DEF.match(line):
            out.append(f"  {i}: {line.strip()[:110]}")
            if len(out) >= 60:
                out.append("  ...")
                break
    return out


def build_map(root: Path, max_chars: int = 12000, detail_tests: bool = False) -> str:
    """Outline of the project: one line per file, plus definitions for source files."""
    root = root.resolve()
    lines = ["Project outline (generated; line numbers are current):"]
    for p in _files(root):
        rel = p.relative_to(root)
        if p.suffix not in _TEXT:
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        lines.append(f"{rel} ({text.count(chr(10)) + 1} lines)")
        is_test = "test" in rel.parts[0].lower() or rel.name.startswith("test_")
        if is_test and not detail_tests:
            continue
        if p.suffix == ".py":
            lines += _python(p, text)
        elif p.suffix not in {".md", ".toml", ".json", ".yaml", ".yml", ".txt", ".cfg", ".ini"}:
            lines += _generic(text)
    out = "\n".join(lines)
    return out if len(out) <= max_chars else out[:max_chars] + "\n... (outline cut)"
