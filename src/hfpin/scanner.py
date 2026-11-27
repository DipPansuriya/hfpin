"""Find Hugging Face Hub downloads in Python source code."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

SHA_RE = re.compile(r"[0-9a-f]{40}")
REPO_ID_RE = re.compile(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?")
IGNORE_MARKER = "hfpin: ignore"

# load_dataset() names that are local file loaders, not Hub repos.
BUILTIN_DATASET_BUILDERS = {
    "arrow",
    "audiofolder",
    "csv",
    "generator",
    "imagefolder",
    "json",
    "pandas",
    "parquet",
    "spark",
    "sql",
    "text",
    "videofolder",
    "webdataset",
    "xml",
}

SKIP_DIRS = {
    ".git",
    ".hg",
    ".mypy_cache",
    ".nox",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "site-packages",
    "venv",
}

# (line, byte column) as reported by the ast module.
Position = Tuple[int, int]


@dataclass
class Finding:
    path: str
    line: int
    col: int
    call: str
    repo_id: str
    repo_type: str
    revision: Optional[str]
    trust_remote_code: bool
    insert_at: Position
    repo_span: Optional[Tuple[Position, Position]] = None
    revision_span: Optional[Tuple[Position, Position]] = None
    # Indentation for a new argument line when arguments are one per line.
    arg_indent: Optional[str] = None

    @property
    def status(self) -> str:
        if self.revision is None:
            return "unpinned"
        if SHA_RE.fullmatch(self.revision):
            return "pinned"
        return "mutable"


def _call_name(func: ast.expr) -> Optional[str]:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _str_const(node: Optional[ast.expr]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _kwarg(call: ast.Call, *names: str) -> Optional[ast.keyword]:
    for keyword in call.keywords:
        if keyword.arg in names:
            return keyword
    return None


def _arg(call: ast.Call, index: int, *names: str) -> Optional[ast.expr]:
    keyword = _kwarg(call, *names)
    if keyword is not None:
        return keyword.value
    if len(call.args) > index and not any(isinstance(a, ast.Starred) for a in call.args[: index + 1]):
        return call.args[index]
    return None


def _target(call: ast.Call) -> Optional[Tuple[ast.expr, str]]:
    """Return the repo id expression and repo type for a Hub download call."""
    name = _call_name(call.func)
    if name == "from_pretrained":
        node = _arg(call, 0, "pretrained_model_name_or_path", "model_id")
        if _str_const(node) is None:
            # PeftModel.from_pretrained(base_model, "org/adapter")
            node = _arg(call, 1, "model_id")
        return (node, "model") if node is not None else None
    if name == "SentenceTransformer":
        node = _arg(call, 0, "model_name_or_path")
        return (node, "model") if node is not None else None
    if name == "pipeline":
        node = _arg(call, 1, "model")
        return (node, "model") if node is not None else None
    if name in ("hf_hub_download", "snapshot_download"):
        node = _arg(call, 0, "repo_id")
        if node is None:
            return None
        repo_type = _str_const(getattr(_kwarg(call, "repo_type"), "value", None)) or "model"
        return node, repo_type
    if name == "load_dataset":
        node = _arg(call, 0, "path")
        return (node, "dataset") if node is not None else None
    return None


def _looks_like_hub_id(value: str, repo_type: str, base_dir: Path) -> bool:
    if not REPO_ID_RE.fullmatch(value):
        return False
    if repo_type == "dataset" and value in BUILTIN_DATASET_BUILDERS:
        return False
    # A path that exists next to the file or in the working directory is local.
    return not ((base_dir / value).exists() or Path(value).exists())


def _end(node: ast.AST) -> Position:
    return node.end_lineno, node.end_col_offset  # type: ignore[attr-defined]


def scan_source(source: str, path: str = "<string>") -> Iterator[Finding]:
    """Yield a Finding for every Hub download call with a literal repo id."""
    tree = ast.parse(source, filename=path)
    lines = source.splitlines()
    base_dir = Path(path).parent

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = _target(node)
        if target is None:
            continue
        repo_node, repo_type = target
        repo_id = _str_const(repo_node)
        if repo_id is None or repo_type not in ("model", "dataset", "space"):
            continue
        if not _looks_like_hub_id(repo_id, repo_type, base_dir):
            continue
        call_lines = lines[node.lineno - 1 : node.end_lineno]
        if any(IGNORE_MARKER in line for line in call_lines):
            continue

        revision_kw = _kwarg(node, "revision")
        revision: Optional[str] = None
        revision_span = None
        if revision_kw is not None:
            revision = _str_const(revision_kw.value)
            if revision is None:
                # Computed revision (variable, f-string, ...): can't judge it.
                continue
            value = revision_kw.value
            revision_span = ((value.lineno, value.col_offset), _end(value))

        trust_kw = _kwarg(node, "trust_remote_code")
        trust_remote_code = trust_kw is not None and not (
            isinstance(trust_kw.value, ast.Constant) and trust_kw.value.value is False
        )

        last_arg = max(
            list(node.args) + list(node.keywords),
            key=lambda n: (n.lineno, n.col_offset),
        )
        arg_indent = None
        if last_arg.lineno > node.lineno:
            arg_line = lines[last_arg.lineno - 1]
            arg_indent = arg_line[: len(arg_line) - len(arg_line.lstrip())]
        line_bytes = lines[node.lineno - 1].encode()
        col = len(line_bytes[: node.col_offset].decode(errors="replace"))
        yield Finding(
            path=path,
            line=node.lineno,
            col=col + 1,
            call=ast.unparse(node.func),
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            trust_remote_code=trust_remote_code,
            insert_at=_end(last_arg),
            repo_span=((repo_node.lineno, repo_node.col_offset), _end(repo_node)),
            revision_span=revision_span,
            arg_indent=arg_indent,
        )


def iter_python_files(paths, exclude=()) -> Iterator[Path]:
    for raw in paths:
        root = Path(raw)
        if root.is_file():
            yield root
            continue
        for file in sorted(root.rglob("*.py")):
            rel = file.relative_to(root)
            if any(part in SKIP_DIRS for part in rel.parts[:-1]):
                continue
            if any(file.match(pattern) for pattern in exclude):
                continue
            yield file
