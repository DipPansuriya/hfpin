"""Rewrite source code so Hub downloads use an exact commit."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .scanner import Finding, Position


def _offset(lines: List[bytes], position: Position) -> int:
    line, col = position
    return sum(len(chunk) for chunk in lines[: line - 1]) + col


def _quoted(data: bytes, begin: int, text: str) -> str:
    quote = data[begin : begin + 1].decode()
    quote = quote if quote in ("'", '"') else '"'
    return f"{quote}{text}{quote}"


def pin_source(
    source: str,
    pins: Sequence[Tuple[Finding, str]],
    renames: Optional[Sequence[Tuple[Finding, str]]] = None,
) -> str:
    """Return ``source`` with each finding pinned to its commit sha.

    ``renames`` replaces the repo id of a finding, e.g. with its canonical name.
    """
    data = source.encode()
    lines = data.splitlines(keepends=True)
    edits = []
    for finding, new_id in renames or ():
        if finding.repo_span is not None:
            start, end = finding.repo_span
            begin = _offset(lines, start)
            edits.append((begin, _offset(lines, end), _quoted(data, begin, new_id)))
    for finding, sha in pins:
        if finding.revision_span is not None:
            start, end = finding.revision_span
            begin = _offset(lines, start)
            edits.append((begin, _offset(lines, end), _quoted(data, begin, sha)))
        elif finding.arg_indent is not None:
            at = _offset(lines, finding.insert_at)
            rest = data[at:].lstrip(b" \t")
            if rest.startswith(b","):
                at = data.index(b",", at) + 1
                edits.append((at, at, f'\n{finding.arg_indent}revision="{sha}",'))
            else:
                edits.append((at, at, f',\n{finding.arg_indent}revision="{sha}"'))
        else:
            at = _offset(lines, finding.insert_at)
            edits.append((at, at, f', revision="{sha}"'))

    for begin, end, text in sorted(edits, reverse=True):
        data = data[:begin] + text.encode() + data[end:]
    return data.decode()
