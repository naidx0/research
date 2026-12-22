"""Where each harness keeps its session logs, and the files found there."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Relative to the home directory. Codex moves old rollouts to archived_sessions.
DEFAULT_ROOTS = {
    "claude-code": [".claude/projects"],
    "codex": [".codex/sessions", ".codex/archived_sessions"],
    "omp": [".omp/agent/sessions"],
    "pi": [".pi/agent/sessions"],
}
HARNESSES = tuple(DEFAULT_ROOTS)


@dataclass(frozen=True)
class Source:
    harness: str
    path: Path
    size: int
    mtime_ns: int

    @property
    def subagent(self) -> bool:
        return self.harness == "claude-code" and self.path.parent.name == "subagents"


def _files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(root.rglob("*.jsonl")) if root.is_dir() else []


def discover(
    home: Path | None,
    extra: list[tuple[str, Path]] = (),
    harnesses: set[str] | None = None,
) -> list[Source]:
    """Session files under the default roots of `home` (skipped when None) plus `extra`."""
    roots: list[tuple[str, Path]] = []
    if home is not None:
        roots += [(h, home / rel) for h, rels in DEFAULT_ROOTS.items() for rel in rels]
    roots += list(extra)
    seen: set[Path] = set()
    found = []
    for harness, root in roots:
        if harness not in DEFAULT_ROOTS:
            raise ValueError(f"unknown harness {harness!r}; expected one of {', '.join(HARNESSES)}")
        if harnesses and harness not in harnesses:
            continue
        for path in _files(root):
            if path in seen:
                continue
            seen.add(path)
            st = path.stat()
            found.append(Source(harness, path, st.st_size, st.st_mtime_ns))
    return found
