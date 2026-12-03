"""Per-task structured memory: typed notes with file references and links.

Memory lives in the agent process for one trial only. It is never shared
between tasks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

KINDS = (
    "env",
    "location",
    "fact",
    "hypothesis",
    "root_cause",
    "plan",
    "test",
    "tried",
    "todo",
    "done",
)

# Rendering order: what the model most needs after losing context comes first.
_RENDER_ORDER = (
    "root_cause",
    "plan",
    "todo",
    "location",
    "test",
    "fact",
    "hypothesis",
    "tried",
    "done",
    "env",
)

MAX_TEXT_CHARS = 1500


@dataclass
class Note:
    id: str
    kind: str
    text: str
    refs: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    step: int = 0

    def render(self) -> str:
        line = f"[{self.id}] {self.text}"
        if self.refs:
            line += f" (refs: {', '.join(self.refs)})"
        if self.links:
            line += f" (links: {', '.join(self.links)})"
        return line


class Memory:
    def __init__(self) -> None:
        self._notes: dict[str, Note] = {}
        self._next = 1

    def __len__(self) -> int:
        return len(self._notes)

    def add(
        self,
        kind: str,
        text: str,
        refs: list[str] | None = None,
        links: list[str] | None = None,
        step: int = 0,
    ) -> Note:
        kind = kind if kind in KINDS else "fact"
        note = Note(
            id=f"n{self._next}",
            kind=kind,
            text=text.strip()[:MAX_TEXT_CHARS],
            refs=[str(r) for r in (refs or [])][:10],
            links=[str(link) for link in (links or [])][:10],
            step=step,
        )
        self._next += 1
        self._notes[note.id] = note
        return note

    def handle(self, args: dict[str, Any], step: int) -> str:
        """Execute one memory tool call and return the tool result text."""
        action = str(args.get("action") or "").strip()
        note_id = str(args.get("id") or "").strip()
        if action == "add":
            text = str(args.get("text") or "").strip()
            if not text:
                return "memory error: add requires non-empty text."
            note = self.add(
                str(args.get("kind") or "fact"),
                text,
                _str_list(args.get("refs")),
                _str_list(args.get("links")),
                step,
            )
            return f"Saved {note.id} ({note.kind}). Notes: {len(self)}."
        if action == "update":
            note = self._notes.get(note_id)
            if note is None:
                return f"memory error: no note with id {note_id!r}."
            if args.get("text"):
                note.text = str(args["text"]).strip()[:MAX_TEXT_CHARS]
            if args.get("kind") in KINDS:
                note.kind = str(args["kind"])
            if args.get("refs") is not None:
                note.refs = _str_list(args.get("refs"))[:10]
            if args.get("links") is not None:
                note.links = _str_list(args.get("links"))[:10]
            note.step = step
            return f"Updated {note.id}."
        if action == "delete":
            if self._notes.pop(note_id, None) is None:
                return f"memory error: no note with id {note_id!r}."
            return f"Deleted {note_id}. Notes: {len(self)}."
        if action == "list":
            kind = args.get("kind")
            return self.render(kinds=[str(kind)] if kind else None) or "(memory is empty)"
        if action == "search":
            query = str(args.get("query") or args.get("text") or "").lower()
            if not query:
                return "memory error: search requires query."
            hits = [
                n
                for n in self._notes.values()
                if query in n.text.lower()
                or any(query in r.lower() for r in n.refs)
            ]
            return "\n".join(n.render() for n in hits) or "(no matching notes)"
        return (
            "memory error: action must be one of add, update, delete, list, search."
        )

    def render(self, kinds: list[str] | None = None, max_chars: int = 8000) -> str:
        lines: list[str] = []
        for kind in _RENDER_ORDER:
            if kinds and kind not in kinds:
                continue
            notes = [n for n in self._notes.values() if n.kind == kind]
            if not notes:
                continue
            lines.append(f"{kind}:")
            lines.extend(f"  {n.render()}" for n in notes)
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[:max_chars] + "\n  ... (memory truncated; use memory list/search)"
        return text

    def snapshot(self) -> list[dict[str, Any]]:
        return [vars(n).copy() for n in self._notes.values()]


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]
