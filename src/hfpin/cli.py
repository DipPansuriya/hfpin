"""Command line interface."""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import __version__
from .hub import Hub, HubError, RepoInfo, RepoNotFound, default_token
from .rewrite import pin_source
from .scanner import Finding, iter_python_files, scan_source


class Problem:
    def __init__(self, finding: Finding, level: str, kind: str, message: str):
        self.finding = finding
        self.level = level
        self.kind = kind
        self.message = message

    def as_dict(self) -> dict:
        f = self.finding
        return {
            "path": f.path,
            "line": f.line,
            "column": f.col,
            "level": self.level,
            "kind": self.kind,
            "message": self.message,
            "call": f.call,
            "repo_id": f.repo_id,
            "repo_type": f.repo_type,
            "revision": f.revision,
        }


def collect(paths: Sequence[str], exclude: Sequence[str]) -> List[Finding]:
    findings: List[Finding] = []
    for file in iter_python_files(paths, exclude):
        try:
            source = file.read_text(encoding="utf-8")
            findings.extend(scan_source(source, str(file)))
        except (SyntaxError, UnicodeDecodeError) as error:
            print(f"hfpin: skipping {file}: {error}", file=sys.stderr)
    findings.sort(key=lambda f: (f.path, f.line, f.col))
    return findings


def _label(f: Finding) -> str:
    return f"{f.repo_type} '{f.repo_id}' ({f.call})"


def is_renamed(f: Finding, info: RepoInfo) -> bool:
    return info.repo_id.lower() != f.repo_id.lower()


def rename_problem(f: Finding, info: RepoInfo) -> Problem:
    if "/" not in f.repo_id:
        return Problem(
            f,
            "error",
            "renamed",
            f"'{f.repo_id}' is a legacy id for '{info.repo_id}': "
            "huggingface_hub 2.x rejects ids without a namespace",
        )
    return Problem(f, "warning", "renamed", f"'{f.repo_id}' was renamed to '{info.repo_id}'")


def evaluate(findings: List[Finding], args: argparse.Namespace, hub: Optional[Hub]) -> List[Problem]:
    problems: List[Problem] = []
    for f in findings:
        if f.status == "unpinned":
            problems.append(Problem(f, "error", "unpinned", f"unpinned {_label(f)}: add revision=<commit sha>"))
        elif f.status == "mutable" and not args.allow_mutable:
            problems.append(
                Problem(f, "error", "mutable", f"{_label(f)} uses revision '{f.revision}', which can change: use a commit sha")
            )
        if f.trust_remote_code:
            hint = "" if f.status == "pinned" else " and the code can change at any time"
            problems.append(
                Problem(f, "warning", "remote-code", f"trust_remote_code runs Python code from '{f.repo_id}'{hint}")
            )
        if hub is None:
            continue
        try:
            info = hub.resolve(f.repo_id, f.repo_type, f.revision or "main")
        except RepoNotFound as error:
            problems.append(Problem(f, "error", "not-found", f"{error} (typo, private repo, or a made-up name?)"))
            continue
        if is_renamed(f, info):
            problems.append(rename_problem(f, info))
        if info.gated:
            problems.append(Problem(f, "warning", "gated", f"'{info.repo_id}' is gated: users must accept its terms"))
        license_name = info.license or "none"
        for pattern in args.deny_license:
            if any(fnmatch(name.strip(), pattern) for name in license_name.split(",")):
                problems.append(
                    Problem(f, "error", "license", f"'{info.repo_id}' has license '{license_name}' (denied by '{pattern}')")
                )
                break
    return problems


def _print_problems(problems: List[Problem], fmt: str, files: int) -> None:
    if fmt == "json":
        print(json.dumps([p.as_dict() for p in problems], indent=2))
        return
    for p in problems:
        f = p.finding
        if fmt == "github":
            print(f"::{p.level} file={f.path},line={f.line},col={f.col},title=hfpin {p.kind}::{p.message}")
        else:
            prefix = "" if p.level == "error" else "warning: "
            print(f"{f.path}:{f.line}:{f.col}: {prefix}{p.message}")
    if fmt == "text":
        errors = sum(p.level == "error" for p in problems)
        if errors:
            fixable = any(p.kind in ("unpinned", "mutable", "renamed") for p in problems)
            rename = " --rename" if any(p.kind == "renamed" for p in problems) else ""
            hint = f" Run `hfpin pin{rename}` to fix." if fixable else ""
            print(f"\n{errors} problem(s) found.{hint}")
        else:
            print(f"All Hugging Face downloads are pinned ({files} checked).")


def cmd_check(args: argparse.Namespace) -> int:
    findings = collect(args.paths, args.exclude)
    hub = Hub(token=args.token or default_token()) if (args.online or args.deny_license) else None
    try:
        problems = evaluate(findings, args, hub)
    except HubError as error:
        print(f"hfpin: {error}", file=sys.stderr)
        return 2
    _print_problems(problems, args.format, len(findings))
    return 1 if any(p.level == "error" for p in problems) else 0


def cmd_pin(args: argparse.Namespace) -> int:
    findings = collect(args.paths, args.exclude)
    if not args.rename:
        findings = [f for f in findings if f.status != "pinned"]
    hub = Hub(token=args.token or default_token())
    by_file: Dict[str, list] = {}
    renames_by_file: Dict[str, list] = {}
    failed = 0
    for f in findings:
        try:
            info: RepoInfo = hub.resolve(f.repo_id, f.repo_type, f.revision or "main")
        except RepoNotFound as error:
            print(f"{f.path}:{f.line}:{f.col}: skipped: {error}", file=sys.stderr)
            failed += 1
            continue
        except HubError as error:
            print(f"hfpin: {error}", file=sys.stderr)
            return 2
        renamed = is_renamed(f, info)
        if f.status == "pinned" and not renamed:
            continue
        changes = []
        if renamed and args.rename:
            renames_by_file.setdefault(f.path, []).append((f, info.repo_id))
            changes.append(f"{f.repo_id} -> {info.repo_id}")
        if f.status != "pinned":
            by_file.setdefault(f.path, []).append((f, info.sha))
            note = f" (now '{info.repo_id}', use --rename)" if renamed and not args.rename else ""
            changes.append(f"{f.repo_id}@{f.revision or 'main'} -> {info.sha[:12]}{note}")
        print(f"{f.path}:{f.line}:{f.col}: " + ", ".join(changes), file=sys.stderr)

    for path in sorted(set(by_file) | set(renames_by_file)):
        source = Path(path).read_text(encoding="utf-8")
        updated = pin_source(source, by_file.get(path, []), renames_by_file.get(path))
        if args.dry_run:
            sys.stdout.writelines(
                difflib.unified_diff(
                    source.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=f"a/{path}",
                    tofile=f"b/{path}",
                )
            )
        else:
            Path(path).write_text(updated, encoding="utf-8")

    pinned = sum(len(p) for p in by_file.values())
    verb = "Would pin" if args.dry_run else "Pinned"
    summary = f"{verb} {pinned} download(s)"
    if args.rename:
        summary += f", renamed {sum(len(r) for r in renames_by_file.values())} id(s)"
    files = len(set(by_file) | set(renames_by_file))
    print(f"{summary} in {files} file(s).", file=sys.stderr)
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hfpin",
        description="Pin Hugging Face models and datasets in your code to exact commits.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("paths", nargs="*", default=["."], help="files or directories (default: .)")
        p.add_argument("--exclude", action="append", default=[], metavar="GLOB", help="skip files matching GLOB")
        p.add_argument("--token", help="Hugging Face token (default: HF_TOKEN or the huggingface-cli login)")

    check = sub.add_parser("check", help="report unpinned downloads (exit 1 if any)")
    common(check)
    check.add_argument("--format", choices=("text", "json", "github"), default="text")
    check.add_argument("--allow-mutable", action="store_true", help="accept branch and tag revisions")
    check.add_argument("--online", action="store_true", help="also verify repos exist on the Hub and flag renamed ids")
    check.add_argument(
        "--deny-license",
        action="append",
        default=[],
        metavar="PATTERN",
        help="fail on licenses matching PATTERN, e.g. 'cc-by-nc*' (implies --online)",
    )
    check.set_defaults(func=cmd_check)

    pin = sub.add_parser("pin", help="rewrite files to pin downloads to the current commit")
    common(pin)
    pin.add_argument("--dry-run", action="store_true", help="print a diff instead of writing files")
    pin.add_argument(
        "--rename",
        action="store_true",
        help="also replace legacy or renamed repo ids with their canonical name",
    )
    pin.set_defaults(func=cmd_pin)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
