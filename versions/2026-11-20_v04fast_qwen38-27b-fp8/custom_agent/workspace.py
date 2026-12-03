"""Repository-level helpers: environment probe, patch hygiene and diff.

Everything here is language-agnostic and runs through BaseEnvironment.exec,
so it works in any task image that has bash and git.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from dataclasses import dataclass, field

REPO = "/testbed"
SCRATCH_DIR = ".agent_scratch"
OUTPUT_DIR = "/tmp/agent_out"

GIT_SAFE = "git config --global --add safe.directory '*' >/dev/null 2>&1 || true"

PROBE_SCRIPT = r"""
set +e
cd /testbed || exit 0
git config --global --add safe.directory '*' >/dev/null 2>&1
mkdir -p /tmp/agent_out
echo "### git"
git log --oneline -1 2>/dev/null
echo "tracked files: $(git ls-files | wc -l | tr -d ' ')"
git status --porcelain 2>/dev/null | head -20
echo "### top-level"
ls -A | head -60 | tr '\n' ' '; echo
echo "### extensions"
git ls-files | sed -n 's/.*\.\([A-Za-z0-9]*\)$/\1/p' | sort | uniq -c | sort -rn | head -10
echo "### manifests"
for f in go.mod go.work package.json pnpm-lock.yaml yarn.lock package-lock.json tsconfig.json \
         pyproject.toml setup.py setup.cfg tox.ini pytest.ini noxfile.py requirements.txt \
         composer.json phpunit.xml phpunit.xml.dist phpunit.dist.xml pest.php \
         Cargo.toml pom.xml build.gradle build.gradle.kts settings.gradle settings.gradle.kts gradlew mvnw \
         Gemfile Rakefile .rspec mix.exs CMakeLists.txt meson.build Makefile Package.swift \
         build.sbt pubspec.yaml deno.json; do
  [ -e "$f" ] && echo "$f"
done
ls *.sln *.csproj 2>/dev/null | head -5
[ -d vendor ] && echo "vendor/ present"
[ -d node_modules ] && echo "node_modules/ present"
echo "### tools"
for t in bash python3 python pip pytest go gofmt php composer node npm npx yarn pnpm deno \
         java javac mvn gradle kotlinc cargo rustc ruby bundle rspec dotnet gcc g++ make cmake \
         rg grep find sed awk perl timeout jq; do
  command -v "$t" >/dev/null 2>&1 && printf '%s ' "$t"
done; echo
[ -x vendor/bin/phpunit ] && echo "vendor/bin/phpunit present"
[ -x vendor/bin/pest ] && echo "vendor/bin/pest present"
ls node_modules/.bin 2>/dev/null | grep -E '^(jest|vitest|mocha|ava|tap|tsc|eslint)$' | sed 's/^/node_modules\/.bin\//'
echo "### test-scripts"
[ -f package.json ] && grep -E '"(test|test:[a-z]+|unit)"[[:space:]]*:' package.json | head -5
[ -f composer.json ] && grep -E '"(test|tests|phpunit)"[[:space:]]*:' composer.json | head -3
[ -f Makefile ] && grep -E '^(test|check)[A-Za-z0-9_-]*:' Makefile | head -5
[ -f tox.ini ] && grep -E '^(commands|testpaths)' tox.ini | head -3
[ -f pyproject.toml ] && grep -E '^(testpaths|addopts)' pyproject.toml | head -3
echo "### ci"
ls .github/workflows 2>/dev/null | head -10 | tr '\n' ' '; echo
grep -h -E '^[[:space:]]*(- )?run:.*(test|pytest|phpunit|pest|go (test|vet)|jest|vitest|mocha|cargo|mvn|gradle|rspec|rake|dotnet|make|tox|nox)' \
  .github/workflows/*.yml .github/workflows/*.yaml 2>/dev/null | sed 's/^[[:space:]]*//' | sort -u | head -15
echo "### test-dirs"
git ls-files | grep -E '(^|/)(tests?|__tests__|spec|testdata)/' | awk -F/ '{print $1"/"$2}' | sort | uniq -c | sort -rn | head -8
"""

_TEST_DIRS = {"test", "tests", "__tests__", "testdata", "test_data", "test-data"}
# Ruby/JS spec directories hold tests, but "spec" also names API specs.
_SPEC_DIRS = {"spec", "specs"}
_CODE_EXTS = {
    "py", "go", "php", "js", "jsx", "ts", "tsx", "mjs", "cjs", "rb", "java", "kt",
    "kts", "scala", "rs", "cs", "fs", "swift", "c", "cc", "cpp", "h", "hpp", "ex",
    "exs", "dart", "lua", "sh",
}
_TEST_FILE_RES = [
    re.compile(p)
    for p in (
        r"_test\.go$",
        r"(^|/)test_[^/]*\.py$",
        r"_tests?\.py$",
        r"(^|/)conftest\.py$",
        r"Tests?\.php$",
        r"(Test|Tests|IT|Spec)\.(java|kt|scala|groovy)$",
        r"\.(test|spec)\.(js|jsx|ts|tsx|mjs|cjs|mts|cts)$",
        r"_(spec|test)\.rb$",
        r"(^|/)test_[^/]*\.rb$",
        r"Tests?\.(cs|fs|swift)$",
        r"_test\.(exs|dart|cc|cpp|c|rs)$",
    )
]
_TEMP_RES = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^(reproduce|repro)[\w.-]*$",
        r"^(debug|scratch|tmp|temp)[_-][\w.-]*\.(py|go|php|js|mjs|cjs|ts|rb|sh|java|rs|txt|log|out)$",
        r"\.(orig|rej|bak|swp|swo)$",
        r"~$",
        r"^(change|changes|fix|model_patch|patch)\.(diff|patch)$",
        r"^nohup\.out$",
    )
]
_LARGE_UNTRACKED_BYTES = 2 * 1024 * 1024


def is_test_path(path: str) -> bool:
    parts = path.split("/")
    dirs = [p.lower() for p in parts[:-1]]
    ext = parts[-1].rsplit(".", 1)[-1].lower() if "." in parts[-1] else ""
    if any(d in _TEST_DIRS for d in dirs):
        return True
    if any(d in _SPEC_DIRS for d in dirs) and ext in _CODE_EXTS:
        return True
    return any(r.search(path) for r in _TEST_FILE_RES)


def is_temp_path(path: str) -> bool:
    if path == SCRATCH_DIR or path.startswith(SCRATCH_DIR + "/"):
        return True
    name = posixpath.basename(path)
    return any(r.search(name) for r in _TEMP_RES)


@dataclass
class StatusEntry:
    code: str
    path: str

    @property
    def untracked(self) -> bool:
        return self.code == "??"


@dataclass
class CleanupReport:
    removed: list[str] = field(default_factory=list)
    reverted: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = []
        if self.removed:
            lines.append("Removed untracked files: " + ", ".join(self.removed[:30]))
        if self.reverted:
            lines.append("Reverted test-file edits: " + ", ".join(self.reverted[:30]))
        if self.errors:
            lines.append("Cleanup errors: " + "; ".join(self.errors[:5]))
        return "\n".join(lines) or "Cleanup: nothing to remove."


def parse_status_z(raw: str) -> list[StatusEntry]:
    """Parse `git status --porcelain=v1 -z` output."""
    entries: list[StatusEntry] = []
    fields = raw.split("\0")
    i = 0
    while i < len(fields):
        item = fields[i]
        i += 1
        if len(item) < 4:
            continue
        code, path = item[:2], item[3:]
        entries.append(StatusEntry(code=code, path=path))
        if code[0] in "RC":
            i += 1  # skip the rename/copy source path
    return entries


def plan_cleanup(
    entries: list[StatusEntry], sizes: dict[str, int] | None = None
) -> tuple[list[str], list[str]]:
    """Return (paths to delete, tracked paths to restore from HEAD)."""
    sizes = sizes or {}
    remove: list[str] = []
    revert: list[str] = []
    for entry in entries:
        path = entry.path
        if entry.untracked:
            if (
                is_temp_path(path)
                or is_test_path(path)
                or sizes.get(path, 0) > _LARGE_UNTRACKED_BYTES
            ):
                remove.append(path)
        elif is_test_path(path):
            revert.append(path)
    return remove, revert


STATUS_CMD = (
    f"cd {REPO} && {GIT_SAFE}; "
    "git -c core.quotepath=off status --porcelain=v1 -z --untracked-files=all"
)

def diff_command(extra: str = "") -> str:
    """Same collection logic as the verifier's collect hook, in a private index."""
    return (
        f"cd {REPO} && {GIT_SAFE}; export GIT_INDEX_FILE=/tmp/agent_diff.index; "
        'rm -f "$GIT_INDEX_FILE"; git add -A -- . >/dev/null 2>&1; '
        "BASE=$(git rev-list --max-parents=0 HEAD 2>/dev/null | tail -1); "
        '[ -n "$BASE" ] || BASE=HEAD; '
        f'git diff --cached --no-color {extra} "$BASE" -- '
        "':(exclude)junit.xml' ':(exclude)task_tests.json' ':(exclude)*.orig' ':(exclude)*.rej'; "
        'rm -f "$GIT_INDEX_FILE"'
    )


def sizes_command(paths: list[str]) -> str:
    quoted = " ".join(shlex.quote(p) for p in paths)
    return f"cd {REPO} && for f in {quoted}; do [ -f \"$f\" ] && printf '%s\\t%s\\n' \"$(wc -c < \"$f\" | tr -d ' ')\" \"$f\"; done"


def cleanup_command(remove: list[str], revert: list[str]) -> str:
    parts = [f"cd {REPO}", GIT_SAFE]
    if remove:
        parts.append("rm -rf -- " + " ".join(shlex.quote(p) for p in remove))
    parts.append(f"rm -rf -- {SCRATCH_DIR}")
    if revert:
        parts.append(
            "git checkout HEAD -- " + " ".join(shlex.quote(p) for p in revert)
        )
    return " ; ".join(parts)


def changed_source_files(entries: list[StatusEntry]) -> list[str]:
    return [
        e.path
        for e in entries
        if not is_test_path(e.path) and not is_temp_path(e.path) and "D" not in e.code
    ]


_CHECKERS: dict[str, str] = {
    "py": "if command -v python3 >/dev/null; then python3 -m py_compile {f}; elif command -v python >/dev/null; then python -m py_compile {f}; else echo 'no python'; fi",
    "go": "gofmt -l {f} 2>&1 | sed 's/^/needs gofmt: /'; go vet ./$(dirname {f})/ 2>&1 | tail -30",
    "php": "php -l {f}",
    "js": "node --check {f}",
    "mjs": "node --check {f}",
    "cjs": "node --check {f}",
    "rb": "ruby -c {f}",
    "sh": "bash -n {f}",
    "json": "python3 -m json.tool {f} >/dev/null && echo 'valid json'",
    "rs": "cargo check --offline -q 2>&1 | tail -40",
    "ts": "if [ -x node_modules/.bin/tsc ]; then node_modules/.bin/tsc --noEmit -p . 2>&1 | grep -F {f} | head -20; echo 'tsc done'; else echo 'no local tsc'; fi",
    "tsx": "if [ -x node_modules/.bin/tsc ]; then node_modules/.bin/tsc --noEmit -p . 2>&1 | grep -F {f} | head -20; echo 'tsc done'; else echo 'no local tsc'; fi",
}


# Syntax-only checkers fast enough to run after every edit; each exits
# non-zero on a syntax error.
_QUICK_CHECKERS: dict[str, str] = {
    "py": _CHECKERS["py"],
    "go": "gofmt -e -l {f} >/dev/null",
    "php": "php -l {f}",
    "js": "node --check {f}",
    "mjs": "node --check {f}",
    "cjs": "node --check {f}",
    "rb": "ruby -c {f}",
    "sh": "bash -n {f}",
    "json": "python3 -m json.tool {f} >/dev/null",
}


def quick_check_command(path: str) -> str | None:
    """Command that prints syntax errors of one file and nothing when it is
    clean or when the checker is not installed; None for unknown types."""
    ext = path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
    checker = _QUICK_CHECKERS.get(ext)
    if checker is None:
        return None
    # The python checker already copes with a missing interpreter.
    guard = "" if ext == "py" else f"command -v {checker.split()[0]} >/dev/null 2>&1 || exit 0; "
    quoted = shlex.quote(path)
    return (
        f"cd {REPO}; {guard}"
        f"out=$( ( {checker.format(f=quoted)} ) 2>&1 ); rc=$?; "
        "if [ $rc -ne 0 ]; then printf '%s\\n' \"$out\" | head -30; fi"
    )


def check_command(paths: list[str]) -> str:
    lines = [f"cd {REPO}"]
    seen_once: set[str] = set()
    for path in paths[:20]:
        ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
        checker = _CHECKERS.get(ext)
        if checker is None:
            lines.append(f"echo '== {path}: no checker for .{ext} files'")
            continue
        # Project-wide checkers only need to run once.
        if ext in {"rs", "ts", "tsx"}:
            if ext in seen_once:
                continue
            seen_once.add(ext)
        quoted = shlex.quote(path)
        lines.append(f"echo '== {path}'")
        lines.append("( " + checker.format(f=quoted) + " ) 2>&1 | head -60")
    return "\n".join(lines)
