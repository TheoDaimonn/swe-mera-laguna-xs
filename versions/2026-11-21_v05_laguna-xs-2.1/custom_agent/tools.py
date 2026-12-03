"""Tool schemas and file-editing tools that work in any task image.

File contents travel through BaseEnvironment.download_file/upload_file, so the
edit tools need neither python nor any quoting inside the container.
"""

from __future__ import annotations

import difflib
import posixpath
import shlex
import uuid
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment

from .memory import KINDS
from .prompts import SKILLS
from .variant import feature
from .workspace import OUTPUT_DIR, REPO, is_test_path

MAX_FILE_BYTES = 4 * 1024 * 1024
VIEW_DEFAULT_LINES = 300
VIEW_MAX_CHARS = 16000


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOLS: list[dict[str, Any]] = [
    _fn(
        "bash",
        "Run one non-interactive bash command in /testbed and return exit code, stdout and stderr. "
        "Long outputs are truncated; the full output is saved to a file you can grep.",
        {
            "command": {"type": "string", "description": "The bash command to execute."},
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default 180, max 600).",
            },
        },
        ["command"],
    ),
    _fn(
        "view",
        "Show a file with line numbers, or list a directory two levels deep.",
        {
            "path": {"type": "string", "description": "Path relative to /testbed or absolute."},
            "view_range": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional [start_line, end_line], 1-based and inclusive; end -1 means end of file.",
            },
        },
        ["path"],
    ),
    _fn(
        "str_replace",
        "Replace an exact, unique snippet of a file. old_str must match the file exactly, "
        "including indentation, and occur exactly once; include enough surrounding lines to make it unique.",
        {
            "path": {"type": "string"},
            "old_str": {"type": "string", "description": "Exact text to replace."},
            "new_str": {"type": "string", "description": "Replacement text (may be empty)."},
        },
        ["path", "old_str", "new_str"],
    ),
    _fn(
        "create_file",
        "Create a new file with the given content. Refuses to overwrite unless overwrite is true.",
        {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "overwrite": {"type": "boolean"},
        },
        ["path", "content"],
    ),
    _fn(
        "check",
        "Syntax/lint check of files with the tools available in the container "
        "(py_compile, gofmt/go vet, php -l, node --check, ruby -c, cargo check, ...). "
        "Defaults to the files you changed.",
        {"paths": {"type": "array", "items": {"type": "string"}}},
        [],
    ),
    _fn(
        "memory",
        "Your persistent notebook for this task (survives context truncation). "
        "Actions: add (kind, text, refs, links), update (id, ...), delete (id), list (kind optional), search (query).",
        {
            "action": {"type": "string", "enum": ["add", "update", "delete", "list", "search"]},
            "id": {"type": "string", "description": "Note id such as n3 (update/delete)."},
            "kind": {"type": "string", "enum": list(KINDS)},
            "text": {"type": "string"},
            "refs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Related files or symbols, e.g. src/app.py:120 or Parser.parse.",
            },
            "links": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ids of related notes.",
            },
            "query": {"type": "string"},
        },
        ["action"],
    ),
    _fn(
        "skill",
        "Return a short playbook. Names: " + ", ".join(SKILLS) + ".",
        {"name": {"type": "string", "enum": list(SKILLS)}},
        ["name"],
    ),
    _fn("time_left", "Return elapsed and remaining time for this task.", {}, []),
    _fn(
        "submit",
        "Finish the task. The first call shows your final diff for review; call it again to confirm.",
        {},
        [],
    ),
]

TOOL_NAMES = [tool["function"]["name"] for tool in TOOLS]


def resolve_path(path: str) -> str:
    path = (path or "").strip()
    if not path:
        raise ToolError("path is required.")
    if not path.startswith("/"):
        path = posixpath.join(REPO, path)
    return posixpath.normpath(path)


class ToolError(Exception):
    pass


class FileTools:
    def __init__(self, environment: BaseEnvironment, tmp_dir: Path) -> None:
        self.env = environment
        self.tmp_dir = tmp_dir

    async def _exec(self, command: str, timeout: int = 60) -> tuple[int, str]:
        result = await self.env.exec(command=command, cwd=REPO, timeout_sec=timeout)
        return result.return_code, (result.stdout or "") + (result.stderr or "")

    async def _kind(self, path: str) -> str:
        code, out = await self._exec(
            f"if [ -d {shlex.quote(path)} ]; then echo dir; "
            f"elif [ -f {shlex.quote(path)} ]; then echo file; else echo missing; fi"
        )
        return out.strip().splitlines()[-1] if out.strip() else "missing"

    async def read_bytes(self, path: str) -> bytes:
        local = self.tmp_dir / f"dl_{uuid.uuid4().hex}"
        try:
            await self.env.download_file(path, local)
            data = local.read_bytes()
        finally:
            local.unlink(missing_ok=True)
        return data

    async def write_text(self, path: str, text: str, create_dirs: bool = False) -> None:
        local = self.tmp_dir / f"ul_{uuid.uuid4().hex}"
        remote = f"{OUTPUT_DIR}/upload_{uuid.uuid4().hex}"
        local.write_bytes(text.encode("utf-8"))
        try:
            await self._exec(f"mkdir -p {OUTPUT_DIR}")
            await self.env.upload_file(local, remote)
        finally:
            local.unlink(missing_ok=True)
        mkdir = f"mkdir -p {shlex.quote(posixpath.dirname(path))} && " if create_dirs else ""
        # `cat >` keeps the target's inode, mode and owner.
        code, out = await self._exec(
            f"{mkdir}cat {remote} > {shlex.quote(path)}; rc=$?; rm -f {remote}; exit $rc"
        )
        if code != 0:
            raise ToolError(f"writing {path} failed: {out.strip()[:500]}")

    async def upload_text(self, remote: str, text: str) -> None:
        local = self.tmp_dir / f"ul_{uuid.uuid4().hex}"
        local.write_text(text, encoding="utf-8", errors="replace")
        try:
            await self._exec(f"mkdir -p {shlex.quote(posixpath.dirname(remote))}")
            await self.env.upload_file(local, remote)
        finally:
            local.unlink(missing_ok=True)

    async def read_text(self, path: str) -> str:
        kind = await self._kind(path)
        if kind == "missing":
            raise ToolError(f"{path} does not exist.")
        if kind == "dir":
            raise ToolError(f"{path} is a directory.")
        data = await self.read_bytes(path)
        if len(data) > MAX_FILE_BYTES:
            raise ToolError(f"{path} is {len(data)} bytes; use bash (grep/sed) on large files.")
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"{path} is not UTF-8 text ({exc}); use bash for binary files.") from exc

    async def view(self, args: dict[str, Any]) -> str:
        path = resolve_path(str(args.get("path") or ""))
        kind = await self._kind(path)
        if kind == "missing":
            raise ToolError(f"{path} does not exist.")
        if kind == "dir":
            _, out = await self._exec(
                f"find {shlex.quote(path)} -maxdepth 2 -not -path '*/.git' -not -path '*/.git/*' "
                "-not -path '*/node_modules/*' -not -path '*/vendor/*' | sort | head -300"
            )
            return out
        text = await self.read_text(path)
        lines = text.splitlines()
        total = len(lines)
        view_range = args.get("view_range")
        start, end = 1, min(total, VIEW_DEFAULT_LINES)
        if isinstance(view_range, list) and view_range:
            try:
                start = max(1, int(view_range[0]))
                end = int(view_range[1]) if len(view_range) > 1 else start + VIEW_DEFAULT_LINES - 1
            except (TypeError, ValueError) as exc:
                raise ToolError("view_range must be [start_line, end_line].") from exc
            if end == -1 or end > total:
                end = total
        if total and start > total:
            raise ToolError(f"start line {start} is beyond the end of the file ({total} lines).")
        body = "\n".join(f"{i:6d}\t{lines[i - 1]}" for i in range(start, end + 1))
        header = f"{path} ({total} lines), showing {start}-{end}"
        if end < total and not view_range:
            header += "; pass view_range to see more"
        out = f"{header}\n{body}"
        if len(out) > VIEW_MAX_CHARS:
            out = out[:VIEW_MAX_CHARS] + "\n... [output cut; request a smaller view_range]"
        return out

    async def str_replace(self, args: dict[str, Any]) -> str:
        path = resolve_path(str(args.get("path") or ""))
        old = args.get("old_str")
        new = args.get("new_str")
        if not isinstance(old, str) or old == "":
            raise ToolError("old_str must be a non-empty string.")
        if not isinstance(new, str):
            raise ToolError("new_str must be a string (use an empty string to delete).")
        if old == new:
            raise ToolError("old_str and new_str are identical.")
        text = await self.read_text(path)
        count = text.count(old)
        if count == 0 and "\r\n" in text:
            crlf_old, crlf_new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
            if text.count(crlf_old):
                old, new, count = crlf_old, crlf_new, text.count(crlf_old)
        if count == 0 and feature("fuzzy_edit"):
            span = _fuzzy_span(text, old)
            if span is not None:
                start, end, indent_to = span
                # Keep a trailing newline of the matched block in place.
                stripped_new = new[:-1] if old.endswith("\n") and new.endswith("\n") else new
                # new_str is re-based on its own first line, which lands where
                # the first line of the match is.
                indent_from = _leading(next((l for l in stripped_new.split("\n") if l.strip()), ""))
                replacement = _reindent(stripped_new, indent_from, indent_to)
                updated = text[:start] + replacement + text[end:]
                await self.write_text(path, updated)
                note = (
                    "Note: old_str matched only after ignoring whitespace differences"
                    + (f"; indentation of new_str was shifted from {indent_from!r} to {indent_to!r}"
                       if indent_from != indent_to else "")
                    + ". Check the result below."
                )
                return self._edit_result(path, text, updated, start, replacement, note)
        if count == 0:
            raise ToolError(f"old_str was not found in {path}.{_closest_hint(text, old)}")
        if count > 1:
            starts, pos = [], text.find(old)
            while pos != -1 and len(starts) < 10:
                starts.append(text.count("\n", 0, pos) + 1)
                pos = text.find(old, pos + 1)
            raise ToolError(
                f"old_str occurs {count} times in {path} (lines {starts}); "
                "include more surrounding lines to make it unique."
            )
        index = text.find(old)
        updated = text[:index] + new + text[index + len(old):]
        await self.write_text(path, updated)
        return self._edit_result(path, text, updated, index, new, "")

    @staticmethod
    def _edit_result(path: str, text: str, updated: str, index: int, new: str, note: str) -> str:
        first = text.count("\n", 0, index) + 1
        lines = updated.splitlines()
        lo = max(1, first - 3)
        hi = min(len(lines), first + new.count("\n") + 3)
        snippet = "\n".join(f"{i:6d}\t{lines[i - 1]}" for i in range(lo, hi + 1))
        prefix = f"{note}\n" if note else ""
        return f"{prefix}Edited {path}. Lines {lo}-{hi} now:\n{snippet}{_test_file_note(path)}"

    async def create_file(self, args: dict[str, Any]) -> str:
        path = resolve_path(str(args.get("path") or ""))
        content = args.get("content")
        if not isinstance(content, str):
            raise ToolError("content must be a string.")
        kind = await self._kind(path)
        if kind == "dir":
            raise ToolError(f"{path} is a directory.")
        if kind == "file" and not args.get("overwrite"):
            raise ToolError(f"{path} already exists; use str_replace, or pass overwrite=true.")
        await self.write_text(path, content, create_dirs=True)
        return f"Wrote {path} ({content.count(chr(10)) + 1} lines).{_test_file_note(path)}"


def _test_file_note(path: str) -> str:
    if path.startswith(REPO + "/") and is_test_path(path[len(REPO) + 1:]):
        return (
            "\nNote: this is a test file. Test-file edits are reverted and new test files are "
            "deleted before grading; do not rely on them for the fix."
        )
    return ""


def _leading(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _fuzzy_span(text: str, old: str) -> tuple[int, int, str] | None:
    """Find a unique block of whole lines equal to old_str up to whitespace.

    Tries trailing-whitespace differences first, then indentation differences.
    Returns (start, end, indent of the first non-blank matched line), or None
    when there is no match or more than one.
    """
    old_lines = old.split("\n")
    if old_lines and old_lines[-1] == "":
        old_lines.pop()
    if not any(line.strip() for line in old_lines):
        return None
    lines = text.split("\n")
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    n = len(old_lines)
    for normalize in (str.rstrip, str.strip):
        target = [normalize(line) for line in old_lines]
        hits = [
            i for i in range(len(lines) - n + 1)
            if all(normalize(lines[i + k]) == target[k] for k in range(n))
        ]
        if len(hits) == 1:
            i = hits[0]
            k = next(k for k, line in enumerate(old_lines) if line.strip())
            start = offsets[i]
            end = offsets[i + n - 1] + len(lines[i + n - 1])
            return start, end, _leading(lines[i + k])
        if len(hits) > 1:
            return None
    return None


def _reindent(new: str, indent_from: str, indent_to: str) -> str:
    if indent_from == indent_to:
        return new
    out = []
    for line in new.split("\n"):
        if line.strip() and line.startswith(indent_from):
            line = indent_to + line[len(indent_from):]
        out.append(line)
    return "\n".join(out)


def _closest_hint(text: str, old: str) -> str:
    first = next((line for line in old.splitlines() if line.strip()), "")
    if not first:
        return ""
    lines = text.splitlines()
    stripped = [line.strip() for line in lines]
    matches = difflib.get_close_matches(first.strip(), stripped, n=3, cutoff=0.6)
    if not matches:
        return " Re-read the file with view before editing."
    hints = []
    for match in matches:
        number = stripped.index(match) + 1
        hints.append(f"line {number}: {lines[number - 1][:200]}")
    return (
        " Closest lines for the first line of old_str:\n  "
        + "\n  ".join(hints)
        + "\nCheck indentation and whitespace, or view the file again."
    )
