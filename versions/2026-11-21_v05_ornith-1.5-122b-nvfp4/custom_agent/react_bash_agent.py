"""A ReAct-style Harbor agent with file-editing tools, memory and a time budget.

The agent runs in Harbor's host process. Model requests therefore go directly
from the host to the configured OpenAI-compatible endpoint, while tool commands
are executed by Harbor inside the task environment.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import shlex
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, override

import httpx

from harbor.agents.base import BaseAgent
from harbor.agents.model_connection import ModelConnectionSpec
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .memory import Memory
from .prompts import (
    CONTEXT_NOTE,
    EMPTY_DIFF_MESSAGE,
    ENV_BRIEF_HEADER,
    NO_TOOL_CALL_MESSAGE,
    REVIEW_MESSAGE,
    REVIEWER_FEEDBACK,
    REVIEWER_PROMPT,
    REVIEWER_REQUEST,
    SKILLS,
    SYSTEM_PROMPT,
    TIME_WARNINGS,
)
from .tools import TOOL_NAMES, TOOLS, FileTools, ToolError, resolve_path
from .variant import ACTIVE, VARIANT, feature
from .workspace import (
    OUTPUT_DIR,
    PROBE_SCRIPT,
    REPO,
    STATUS_CMD,
    CleanupReport,
    changed_source_files,
    check_command,
    cleanup_command,
    diff_command,
    is_temp_path,
    is_test_path,
    parse_status_z,
    plan_cleanup,
    quick_check_command,
    sizes_command,
)

SUBMIT_COMMAND = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# Request settings per served model name, following each model card. The
# inference servers start with thinking disabled by default so the organizer's
# short tool-call check passes; the agent enables it on every request.
# "phase_kwargs" overrides chat_template_kwargs while the agent is still
# exploring (no source edits yet).
MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "qwen38-27b-fp8": {
        "max_context": 131072,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": True},
        "phase_kwargs": {"explore": {"reasoning_effort": "medium"}},
    },
    "ornith-1.5-122b-nvfp4": {
        "max_context": 131072,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": True},
    },
    "laguna-xs-2.1": {
        "max_context": 131072,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": True},
    },
}
DEFAULT_PROFILE: dict[str, Any] = {"max_context": 65536, "temperature": 0}
_REQUEST_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty")

_BLOCKED_COMMANDS = [
    (re.compile(r"\bgit\s+stash\b"), "git stash"),
    (re.compile(r"\bgit\s+clean\b"), "git clean"),
    (re.compile(r"\bgit\s+reset\s+(--hard|--merge|--keep)\b"), "git reset --hard"),
    (re.compile(r"\bgit\s+checkout\s+(\S+\s+)?(--\s+)?\.(\s|;|&|\||$)"), "git checkout ."),
    (re.compile(r"\bgit\s+restore\s+(--\S+\s+)*\.(\s|;|&|\||$)"), "git restore ."),
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*\s+(/testbed/?|\.|\./?|\*)(\s|;|&|$)"), "rm -r of the repository"),
]
_EDITING_TOOLS = {"str_replace", "create_file"}
_REPEAT_TRACKED = {"bash", "view", "check"}
_CHARS_PER_TOKEN = 3.0
_ELIDE_KEEP_CHUNKS = 6
_ELIDE_HEAD_CHARS = 400
# The fresh-context review runs only with enough time left to act on it.
_REVIEW_MIN_LEFT_SEC = 480
_REVIEW_TIMEOUT_SEC = 240
_REVIEW_MAX_TOKENS = 8192


def _positive_int(value: int | str, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return parsed


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate(text: str | None, limit: int) -> str:
    value = text or ""
    if len(value) <= limit:
        return value
    head = limit // 2
    tail = limit - head
    omitted = len(value) - limit
    return f"{value[:head]}\n... [{omitted} characters omitted] ...\n{value[-tail:]}"


def _cap_lines(text: str, limit: int) -> tuple[str, bool]:
    """Keep the head and tail of `text` on line boundaries."""
    if len(text) <= limit:
        return text, False
    lines = text.splitlines()
    head: list[str] = []
    size = 0
    for line in lines:
        if size + len(line) + 1 > limit // 2:
            break
        head.append(line)
        size += len(line) + 1
    tail: list[str] = []
    size = 0
    for line in reversed(lines[len(head):]):
        if size + len(line) + 1 > limit // 2:
            break
        tail.append(line)
        size += len(line) + 1
    tail.reverse()
    if not head and not tail:
        return _truncate(text, limit), True
    omitted = len(lines) - len(head) - len(tail)
    return "\n".join(head + [f"... [{omitted} lines omitted] ..."] + tail), True


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}m{seconds % 60:02d}s"


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return int(len(json.dumps(messages, ensure_ascii=False)) / _CHARS_PER_TOKEN)


def _cap_strings(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return _truncate(value, limit)
    if isinstance(value, dict):
        return {k: _cap_strings(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_cap_strings(v, limit) for v in value]
    return value


def _test_command_candidates(brief: str) -> list[str]:
    def has(token: str) -> bool:
        return re.search(rf"(^|\s){re.escape(token)}(\s|$)", brief, re.M) is not None

    candidates: list[str] = []
    if has("go.mod"):
        candidates.append("go test ./path/to/pkg/ -run 'TestName' -count=1")
    if any(has(f) for f in ("pyproject.toml", "setup.py", "setup.cfg", "tox.ini", "pytest.ini")):
        candidates.append("python -m pytest path/to/test_file.py -x -q")
    if has("composer.json"):
        if "vendor/bin/pest present" in brief:
            candidates.append("vendor/bin/pest --filter 'name'")
        candidates.append("vendor/bin/phpunit --filter 'testName' path/to/FooTest.php")
    if has("package.json"):
        for runner in ("jest", "vitest", "mocha"):
            if f"node_modules/.bin/{runner}" in brief:
                cmd = {"jest": "npx jest path -t 'name'", "vitest": "npx vitest run path -t 'name'", "mocha": "npx mocha path --grep 'name'"}
                candidates.append(cmd[runner])
        candidates.append("npm test -- <path or pattern>")
    if has("Cargo.toml"):
        candidates.append("cargo test --offline test_name")
    if has("pom.xml"):
        mvn = "./mvnw" if has("mvnw") else "mvn"
        candidates.append(f"{mvn} -o -q test -Dtest='ClassName#method'")
    if has("build.gradle") or has("build.gradle.kts"):
        gradle = "./gradlew" if has("gradlew") else "gradle"
        candidates.append(f"{gradle} test --offline --tests 'ClassName.method'")
    if has("Gemfile"):
        candidates.append("bundle exec rspec spec/path_spec.rb  or  bundle exec rake test TEST=path")
    if re.search(r"\.(csproj|sln)\b", brief):
        candidates.append("dotnet test --no-restore --filter 'FullyQualifiedName~Name'")
    if has("mix.exs"):
        candidates.append("mix test path/to/test.exs:LINE")
    if has("CMakeLists.txt"):
        candidates.append("cmake -S . -B build && cmake --build build -j2 && ctest --test-dir build -R name")
    if re.search(r"^test[A-Za-z0-9_-]*:", brief, re.M):
        candidates.append("make test (see Makefile targets above)")
    return candidates


def _section(brief: str, name: str) -> str:
    match = re.search(rf"^### {name}\n(.*?)(?=^### |\Z)", brief, re.M | re.S)
    return match.group(1).strip() if match else ""


class ReactBashAgent(BaseAgent):
    """Chat-completions ReAct loop with bash, file-editing, memory and timer tools."""

    MODEL_CONNECTION = ModelConnectionSpec(
        api_key_envs=("REACT_AGENT_API_KEY",),
        base_url_envs=("REACT_AGENT_BASE_URL",),
        passthrough=True,
    )

    def __init__(
        self,
        max_steps: int | str = 250,
        max_tokens: int | str = 32768,
        command_timeout_sec: int | str = 180,
        max_command_timeout_sec: int | str = 600,
        request_timeout_sec: int | str = 1200,
        time_budget_sec: int | str = 1800,
        reserve_sec: int | str = 120,
        max_tool_output_chars: int | str = 12000,
        workdir: str = REPO,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.max_steps = _positive_int(max_steps, "max_steps")
        self.max_tokens = _positive_int(max_tokens, "max_tokens")
        self.command_timeout_sec = _positive_int(command_timeout_sec, "command_timeout_sec")
        self.max_command_timeout_sec = _positive_int(
            max_command_timeout_sec, "max_command_timeout_sec"
        )
        self.request_timeout_sec = _positive_int(request_timeout_sec, "request_timeout_sec")
        self.time_budget_sec = _positive_int(time_budget_sec, "time_budget_sec")
        self.reserve_sec = _positive_int(reserve_sec, "reserve_sec")
        self.max_tool_output_chars = _positive_int(
            max_tool_output_chars, "max_tool_output_chars"
        )
        self.workdir = workdir

    @staticmethod
    @override
    def name() -> str:
        return "react-bash-agent"

    @override
    def version(self) -> str:
        return f"0.4.0+{ACTIVE}"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        # The implementation runs in Harbor's host process and uses only
        # dependencies already pinned by this repository.
        return None

    # ------------------------------------------------------------------ utils

    def _api_model_name(self) -> str:
        if not self.model_name:
            raise ValueError("A model must be supplied with --model")
        if "/" in self.model_name:
            return self.model_name.split("/", 1)[1]
        return self.model_name

    def _profile(self) -> dict[str, Any]:
        name = self._api_model_name()
        overrides = (VARIANT.get("profile_overrides") or {}).get(name, {})
        return {**MODEL_PROFILES.get(name, DEFAULT_PROFILE), **overrides}

    def _elapsed(self) -> float:
        return time.monotonic() - self._t0

    def _remaining(self) -> float:
        return self.time_budget_sec - self._elapsed()

    def _until_stop(self) -> float:
        """Seconds until the agent must stop and leave time for cleanup."""
        return self._remaining() - self.reserve_sec

    def _time_footer(self, step: int) -> str:
        return (
            f"\n[time: {_fmt_duration(self._elapsed())} elapsed, "
            f"{_fmt_duration(self._remaining())} left | step {step}/{self.max_steps}]"
        )

    def _make_client(self, timeout: httpx.Timeout) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=timeout)

    async def _exec(
        self, environment: BaseEnvironment, command: str, timeout: int = 60
    ) -> tuple[int, str, str]:
        result = await environment.exec(command=command, cwd=self.workdir, timeout_sec=timeout)
        return result.return_code, result.stdout or "", result.stderr or ""

    # ---------------------------------------------------------------- context

    def _prompt_budget(self) -> int:
        return int(self._profile()["max_context"]) - self.max_tokens - 2048

    def _chunks(self, messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        chunks: list[list[dict[str, Any]]] = []
        for message in messages[2:]:
            if message.get("role") == "assistant" or not chunks:
                chunks.append([message])
            else:
                chunks[-1].append(message)
        return chunks

    def _request_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return a protocol-valid view of the conversation that fits the context.

        Old turns are dropped in large blocks (with hysteresis) so the request
        prefix stays stable between steps and vLLM prefix caching keeps working.
        """
        prefix = [dict(m) for m in messages[:2]]
        chunks = self._chunks(messages)
        budget = self._prompt_budget()

        def view(cut: int, note: str | None, elide: int | None = None) -> list[dict[str, Any]]:
            elide = self._elide if elide is None else elide
            head = [dict(m) for m in prefix]
            if cut > 0 and note:
                head[1]["content"] = f"{head[1]['content']}\n\n{note}"
            return head + [
                _elided(m) if i < elide and m.get("role") == "tool" else m
                for i in range(cut, len(chunks))
                for m in chunks[i]
            ]

        current = view(self._cut, self._context_note)
        if _estimate_tokens(current) <= budget and not self._force_shrink:
            return current
        target = budget * (0.4 if self._force_shrink else 0.6)
        if feature("elide_outputs"):
            # Cheap first stage: shorten old tool outputs and keep every turn,
            # so the model still sees what it did and why.
            elide = self._elide
            limit = len(chunks) - _ELIDE_KEEP_CHUNKS
            while elide < limit and _estimate_tokens(view(self._cut, self._context_note, elide)) > target:
                elide = min(limit, elide + 4)
            if elide != self._elide:
                self._elide = elide
                self._trajectory["compactions"].append(
                    {"step": self._step, "elided_chunks": elide, "at": _utc_now()}
                )
            current = view(self._cut, self._context_note)
            if _estimate_tokens(current) <= (target if self._force_shrink else budget):
                self._force_shrink = False
                return current
        cut = self._cut
        while cut < len(chunks) - 2 and _estimate_tokens(view(cut, "")) > target:
            cut += 1
        if cut == self._cut and self._force_shrink and cut < len(chunks) - 1:
            cut += 1
        self._force_shrink = False
        if cut != self._cut:
            self._cut = cut
            self._context_note = CONTEXT_NOTE.format(
                dropped=cut,
                memory=self._memory.render(max_chars=8000) or "(empty)",
                status=self._status_cache or "(no changes yet)",
            )
            self._trajectory["compactions"].append(
                {"step": self._step, "dropped_chunks": cut, "at": _utc_now()}
            )
        return view(self._cut, self._context_note)

    def _payload(self, request_messages: list[dict[str, Any]]) -> dict[str, Any]:
        profile = self._profile()
        payload: dict[str, Any] = {
            "model": self._api_model_name(),
            "messages": request_messages,
            "tools": TOOLS,
            "tool_choice": "auto",
        }
        for key in _REQUEST_KEYS:
            if key in profile:
                payload[key] = profile[key]
        template_kwargs = copy.deepcopy(profile.get("chat_template_kwargs") or {})
        template_kwargs.update(
            (profile.get("phase_kwargs") or {}).get(self._phase, {})
        )
        if template_kwargs:
            payload["chat_template_kwargs"] = template_kwargs
        room = int(profile["max_context"]) - _estimate_tokens(request_messages) - 512
        payload["max_tokens"] = max(1024, min(self.max_tokens, room))
        return payload

    async def _chat_completion(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Return the completion, or None when the time budget ran out."""
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if self.session_id:
            headers["X-Session-ID"] = self.session_id

        last_error: Exception | None = None
        max_attempts = 5
        for attempt in range(1, max_attempts + 1):
            budget = self._until_stop()
            if budget < 30:
                return None
            payload = self._payload(self._request_messages(messages))
            timeout = httpx.Timeout(min(float(self.request_timeout_sec), budget), connect=30.0)
            try:
                response = await client.post(
                    endpoint, headers=headers, json=payload, timeout=timeout
                )
                if response.status_code < 400:
                    return response.json()
                detail = _truncate(response.text, 4000)
                error = RuntimeError(f"LLM returned HTTP {response.status_code}: {detail}")
                lowered = response.text.lower()
                if response.status_code == 400 and (
                    "context length" in lowered or "too long" in lowered or "max_tokens" in lowered
                ):
                    self._force_shrink = True
                    last_error = error
                    continue
                if response.status_code not in {408, 409, 429} and not (
                    500 <= response.status_code < 600
                ):
                    raise error
                last_error = error
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
            if attempt < max_attempts:
                await asyncio.sleep(min(2 ** (attempt - 1), max(0.0, self._until_stop() - 30)))
        raise RuntimeError(f"LLM request failed after {max_attempts} attempts: {last_error}")

    # ----------------------------------------------------------- environment

    async def _probe(self, environment: BaseEnvironment) -> str:
        try:
            _, out, err = await self._exec(environment, PROBE_SCRIPT, timeout=90)
        except Exception as exc:  # noqa: BLE001 - the probe must never kill the run
            return f"(environment probe failed: {type(exc).__name__}: {exc})"
        brief = _truncate((out + ("\n" + err if err.strip() else "")).strip(), 7000)
        candidates = _test_command_candidates(brief)
        tools = _section(brief, "tools")
        manifests = " ".join(_section(brief, "manifests").split())
        if manifests:
            self._memory.add("env", f"Manifests: {manifests}")
        if tools:
            self._memory.add("env", f"Tools in container: {tools}")
        if candidates:
            self._memory.add("env", "Test command templates: " + " | ".join(candidates))
        extra = ""
        if candidates:
            extra = "\n### test-command templates\n" + "\n".join(f"- {c}" for c in candidates)
        return brief + extra

    async def _refresh_status(self, environment: BaseEnvironment) -> None:
        try:
            _, out, _ = await self._exec(
                environment,
                f"cd {REPO} && git status --porcelain --untracked-files=all 2>/dev/null | head -60",
                timeout=30,
            )
        except Exception:  # noqa: BLE001
            return
        lines = [line for line in out.splitlines() if line.strip()]
        self._status_cache = "\n".join(lines)
        if self._phase == "explore":
            for line in lines:
                path = line[3:].strip().strip('"')
                if not is_temp_path(path) and not is_test_path(path):
                    self._phase = "fix"
                    break

    async def _status_entries(self, environment: BaseEnvironment):
        _, out, _ = await self._exec(environment, STATUS_CMD, timeout=60)
        return parse_status_z(out)

    async def _cleanup(self, environment: BaseEnvironment) -> CleanupReport:
        report = CleanupReport()
        try:
            entries = await self._status_entries(environment)
            untracked = [e.path for e in entries if e.untracked]
            sizes: dict[str, int] = {}
            if untracked:
                _, out, _ = await self._exec(environment, sizes_command(untracked[:500]), timeout=60)
                for line in out.splitlines():
                    size, _, path = line.partition("\t")
                    if size.isdigit():
                        sizes[path] = int(size)
            remove, revert = plan_cleanup(entries, sizes)
            # Never touch files that were already dirty before the agent started.
            remove = [p for p in remove if p not in self._initial_dirty]
            revert = [p for p in revert if p not in self._initial_dirty]
            code, out, err = await self._exec(
                environment, cleanup_command(remove, revert), timeout=60
            )
            report.removed, report.reverted = remove, revert
            if code != 0 and (out + err).strip():
                report.errors.append(_truncate(out + err, 500))
        except Exception as exc:  # noqa: BLE001
            report.errors.append(f"{type(exc).__name__}: {exc}")
        self._trajectory["cleanups"].append(
            {"step": self._step, "at": _utc_now(), "removed": report.removed,
             "reverted": report.reverted, "errors": report.errors}
        )
        return report

    async def _save_full_output(self, text: str) -> str | None:
        self._outputs_saved += 1
        remote = f"{OUTPUT_DIR}/out_{self._outputs_saved}.txt"
        try:
            await self._files.upload_text(remote, text)
        except Exception:  # noqa: BLE001
            return None
        return remote

    # ----------------------------------------------------------------- tools

    async def _run_bash(self, environment: BaseEnvironment, args: dict[str, Any]) -> str:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return "Tool error: bash requires a non-empty command."
        for pattern, label in _BLOCKED_COMMANDS:
            if pattern.search(command):
                return (
                    f"Blocked: `{label}` would discard work in the repository. To undo one file, "
                    "use `git checkout HEAD -- <file>`; to inspect the original, `git show HEAD:<file>`."
                )
        try:
            requested = int(args.get("timeout") or self.command_timeout_sec)
        except (TypeError, ValueError):
            requested = self.command_timeout_sec
        limit = int(min(max(requested, 5), self.max_command_timeout_sec, self._until_stop() - 15))
        if limit < 5:
            return "Tool error: no time left to run commands. Call submit."
        wrapped = (
            "export PAGER=cat GIT_PAGER=cat TERM=dumb CI=1 PIP_NO_INPUT=1; "
            f"if command -v timeout >/dev/null 2>&1; then timeout -k 5 {limit} bash -c {shlex.quote(command)}; "
            f"else bash -c {shlex.quote(command)}; fi"
        )
        try:
            code, out, err = await self._exec(environment, wrapped, timeout=limit + 20)
        except Exception as exc:  # noqa: BLE001
            return f"Tool execution error: {type(exc).__name__}: {exc}"
        text = f"exit_code: {code}"
        if out:
            text += f"\nstdout:\n{out}"
        if err:
            text += f"\nstderr:\n{err}"
        if code == 124:
            text += f"\n[command timed out after {limit}s: narrow it down or pass a larger timeout]"
        capped, was_cut = _cap_lines(text, self.max_tool_output_chars)
        if was_cut:
            saved = await self._save_full_output(text)
            if saved:
                capped += f"\n[full output saved to {saved}; inspect it with grep or sed -n]"
        await self._refresh_status(environment)
        return capped

    async def _run_check(self, environment: BaseEnvironment, args: dict[str, Any]) -> str:
        paths = args.get("paths")
        if isinstance(paths, list) and paths:
            rel = []
            for p in paths:
                full = resolve_path(str(p))
                rel.append(full[len(REPO) + 1:] if full.startswith(REPO + "/") else full)
        else:
            rel = changed_source_files(await self._status_entries(environment))
        if not rel:
            return "No changed source files to check."
        limit = int(min(240, self._until_stop() - 15))
        if limit < 10:
            return "Tool error: no time left for checks. Call submit."
        try:
            _, out, err = await self._exec(environment, check_command(rel), timeout=limit)
        except Exception as exc:  # noqa: BLE001
            return f"Tool execution error: {type(exc).__name__}: {exc}"
        return _cap_lines((out + err).strip() or "(no output)", self.max_tool_output_chars)[0]

    async def _auto_check(self, environment: BaseEnvironment, args: dict[str, Any]) -> str:
        """Syntax errors in the file just edited, so they are fixed before tests run."""
        if not feature("auto_check"):
            return ""
        full = resolve_path(str(args.get("path") or ""))
        if not full.startswith(REPO + "/"):
            return ""
        rel = full[len(REPO) + 1:]
        command = quick_check_command(rel)
        if command is None or is_test_path(rel) or is_temp_path(rel) or self._until_stop() < 60:
            return ""
        try:
            _, out, err = await self._exec(environment, command, timeout=30)
        except Exception:  # noqa: BLE001 - the check is advisory
            return ""
        errors = (out + err).strip()
        if not errors:
            return ""
        return f"\n[auto-check] Syntax check of {rel} failed:\n{_truncate(errors, 2000)}"

    async def _handle_submit(self, environment: BaseEnvironment) -> tuple[str, bool]:
        report = await self._cleanup(environment)
        try:
            _, diff, _ = await self._exec(environment, diff_command(), timeout=60)
        except Exception as exc:  # noqa: BLE001
            return f"Could not compute the diff ({exc}); submitted as is.", True
        if not diff.strip():
            self._empty_submits += 1
            if self._empty_submits <= 2 and self._until_stop() > 120:
                return EMPTY_DIFF_MESSAGE, False
            return "Submitted with an empty patch.", True
        if not self._reviewed and self._until_stop() > 90:
            self._reviewed = True
            if feature("fresh_review") and self._until_stop() > _REVIEW_MIN_LEFT_SEC:
                verdict = await self._fresh_review(environment)
                if verdict is not None:
                    approved, notes = verdict
                    if approved:
                        return "Submitted after an independent review approved the patch.", True
                    return (
                        REVIEWER_FEEDBACK.format(
                            notes=notes, cleanup=report.summary(), diff=_truncate(diff, 12000)
                        ),
                        False,
                    )
            return (
                REVIEW_MESSAGE.format(cleanup=report.summary(), diff=_truncate(diff, 12000)),
                False,
            )
        return "Submitted.", True

    async def _fresh_review(self, environment: BaseEnvironment) -> tuple[bool, str] | None:
        """One no-tools request with a fresh context; None when it cannot decide."""
        record: dict[str, Any] = {"step": self._step, "at": _utc_now()}
        self._trajectory["reviews"].append(record)
        try:
            _, diff, _ = await self._exec(environment, diff_command("-U15"), timeout=60)
            outputs = [
                str(m.get("content") or "").rsplit("\n[time:", 1)[0]
                for m in self._messages
                if m.get("role") == "tool" and m.get("name") in ("bash", "check")
            ][-2:]
            request = REVIEWER_REQUEST.format(
                issue=_truncate(self._instruction, 12000),
                diff=_truncate(diff, 24000),
                outputs="\n\n".join(_truncate(o, 3000) for o in outputs) or "(none)",
            )
            messages = [
                {"role": "system", "content": REVIEWER_PROMPT},
                {"role": "user", "content": request},
            ]
            payload = self._payload(messages)
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
            payload["max_tokens"] = min(payload["max_tokens"], _REVIEW_MAX_TOKENS)
            limit = min(_REVIEW_TIMEOUT_SEC, self._until_stop() - _REVIEW_MIN_LEFT_SEC / 2)
            response = await self._client.post(
                self._endpoint,
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=httpx.Timeout(limit, connect=30.0),
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:  # noqa: BLE001 - the review is optional
            record["error"] = f"{type(exc).__name__}: {exc}"[:500]
            return None
        prompt_tokens, completion_tokens, cached_tokens = self._usage(data)
        usage = self._trajectory["usage"]
        usage["prompt_tokens"] += prompt_tokens
        usage["completion_tokens"] += completion_tokens
        usage["cached_tokens"] += cached_tokens
        message = ((data.get("choices") or [{}])[0].get("message") or {})
        text = str(message.get("content") or "").strip()
        record["text"] = _truncate(text, 4000)
        match = re.search(r"VERDICT:\s*(APPROVE|CHANGES)", text, re.I)
        if not match:
            record["verdict"] = None
            return None
        record["verdict"] = match.group(1).upper()
        if record["verdict"] == "APPROVE":
            return True, ""
        notes = text[match.end():].strip()
        if not notes:
            return None
        return False, _truncate(notes, 3000)

    async def _dispatch(
        self, environment: BaseEnvironment, name: str, args: dict[str, Any]
    ) -> tuple[str, bool]:
        """Run one tool call; return (result text, task finished)."""
        if name == "bash" and str(args.get("command") or "").strip() == SUBMIT_COMMAND:
            return await self._handle_submit(environment)
        if name in _REPEAT_TRACKED:
            signature = name + json.dumps(args, sort_keys=True)
            recent = self._recent_calls[-12:]
            if recent.count(signature) >= 2:
                self._recent_calls.append(signature)
                return (
                    "Skipped: you already made this exact call twice recently and its result is "
                    "above. Do something different: read other code, form a new hypothesis, or "
                    "write what you learned to memory.",
                    False,
                )
            self._recent_calls.append(signature)
        try:
            if name == "bash":
                return await self._run_bash(environment, args), False
            if name == "view":
                return await self._files.view(args), False
            if name in _EDITING_TOOLS:
                if name == "str_replace":
                    result = await self._files.str_replace(args)
                else:
                    result = await self._files.create_file(args)
                await self._refresh_status(environment)
                return result + await self._auto_check(environment, args), False
            if name == "check":
                return await self._run_check(environment, args), False
            if name == "memory":
                return self._memory.handle(args, self._step), False
            if name == "skill":
                skill = SKILLS.get(str(args.get("name") or ""))
                return skill or "Unknown skill. Available: " + ", ".join(SKILLS), False
            if name == "time_left":
                return (
                    f"Elapsed {_fmt_duration(self._elapsed())}, remaining "
                    f"{_fmt_duration(self._remaining())} of {_fmt_duration(self.time_budget_sec)}. "
                    f"The harness stops you about {_fmt_duration(self.reserve_sec)} before the end.",
                    False,
                )
            if name == "submit":
                return await self._handle_submit(environment)
        except ToolError as exc:
            return f"Tool error: {exc}", False
        except Exception as exc:  # noqa: BLE001
            return f"Tool execution error: {type(exc).__name__}: {exc}", False
        return f"Tool error: unknown tool {name!r}. Available: {', '.join(TOOL_NAMES)}.", False

    # ------------------------------------------------------------------- run

    def _save_trajectory(self, trajectory: dict[str, Any]) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        target = self.logs_dir / "react-bash-trajectory.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(trajectory, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(target)

    @staticmethod
    def _usage(response: dict[str, Any]) -> tuple[int, int, int]:
        usage = response.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(prompt_details.get("cached_tokens") or 0)
        return prompt_tokens, completion_tokens, cached_tokens

    def _time_warning(self) -> str | None:
        fraction = self._elapsed() / self.time_budget_sec
        crossed = [t for t in sorted(TIME_WARNINGS) if fraction >= t and t not in self._warned]
        if not crossed:
            return None
        self._warned.update(crossed)
        return TIME_WARNINGS[crossed[-1]].format(left=_fmt_duration(self._remaining()))

    def _append(self, message: dict[str, Any]) -> None:
        self._messages.append(message)
        self._trajectory["messages"].append(message)

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        access = self.model_connection
        if not access.base_url:
            raise ValueError(
                "No model endpoint configured. Set REACT_AGENT_BASE_URL or OPENAI_BASE_URL."
            )
        if not access.api_key:
            raise ValueError(
                "No API key configured. Set REACT_AGENT_API_KEY or OPENAI_API_KEY "
                "(use 'dummy' for a local vLLM server)."
            )

        self._t0 = time.monotonic()
        self._instruction = instruction
        self._memory = Memory()
        self._phase = "explore"
        self._cut = 0
        self._elide = 0
        self._context_note: str | None = None
        self._force_shrink = False
        self._status_cache = ""
        self._recent_calls: list[str] = []
        self._warned: set[float] = set()
        self._reviewed = False
        self._empty_submits = 0
        self._outputs_saved = 0
        self._step = 0
        tmp = tempfile.TemporaryDirectory(prefix="react-agent-")
        self._files = FileTools(environment, Path(tmp.name))

        endpoint = f"{access.base_url.rstrip('/')}/chat/completions"
        self._trajectory: dict[str, Any] = {
            "agent": self.name(),
            "version": self.version(),
            "variant": VARIANT,
            "model": self._api_model_name(),
            "endpoint": access.base_url,
            "started_at": _utc_now(),
            "max_steps": self.max_steps,
            "time_budget_sec": self.time_budget_sec,
            "messages": [],
            "steps": [],
            "compactions": [],
            "cleanups": [],
            "reviews": [],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0},
            "stop_reason": None,
        }
        trajectory = self._trajectory
        final_answer = ""

        self._initial_dirty: set[str] = set()
        try:
            try:
                self._initial_dirty = {e.path for e in await self._status_entries(environment)}
            except Exception:  # noqa: BLE001
                pass
            brief = await self._probe(environment)
            self._messages: list[dict[str, Any]] = []
            self._append({"role": "system", "content": SYSTEM_PROMPT})
            self._append(
                {"role": "user", "content": f"{instruction}\n\n{ENV_BRIEF_HEADER}\n{brief}"}
            )
            timeout = httpx.Timeout(float(self.request_timeout_sec), connect=30.0)
            async with self._make_client(timeout) as client:
                self._client, self._endpoint, self._api_key = client, endpoint, access.api_key
                for step_number in range(1, self.max_steps + 1):
                    self._step = step_number
                    if self._until_stop() < 45:
                        trajectory["stop_reason"] = "time_budget"
                        break
                    warning = self._time_warning()
                    if warning:
                        self._append({"role": "user", "content": warning})

                    response = await self._chat_completion(
                        client, endpoint, access.api_key, self._messages
                    )
                    if response is None:
                        trajectory["stop_reason"] = "time_budget"
                        break
                    prompt_tokens, completion_tokens, cached_tokens = self._usage(response)
                    trajectory["usage"]["prompt_tokens"] += prompt_tokens
                    trajectory["usage"]["completion_tokens"] += completion_tokens
                    trajectory["usage"]["cached_tokens"] += cached_tokens

                    choices = response.get("choices") or []
                    if not choices:
                        raise RuntimeError("LLM response contains no choices")
                    choice = choices[0]
                    raw_message = choice.get("message") or {}
                    reasoning_content = raw_message.get("reasoning_content") or raw_message.get(
                        "reasoning"
                    )
                    tool_calls = raw_message.get("tool_calls") or []
                    recovered = False
                    if not tool_calls and feature("text_tool_calls"):
                        tool_calls = _text_tool_calls(str(raw_message.get("content") or ""), step_number)
                        recovered = bool(tool_calls)

                    # The stored copy is bounded once, at insertion, so later
                    # requests keep an identical prefix for prefix caching.
                    content = raw_message.get("content")
                    if recovered:
                        # The calls now travel in tool_calls; keep only the prose.
                        content = re.split(r"<tool_call>|<function=", str(content), maxsplit=1)[0].strip() or None
                    assistant_message: dict[str, Any] = {
                        "role": "assistant",
                        "content": _truncate(content, 6000) if content is not None else None,
                    }
                    if reasoning_content:
                        # vLLM returns this as `reasoning`; the chat template
                        # reads `reasoning_content` on the next request.
                        assistant_message["reasoning_content"] = _truncate(
                            str(reasoning_content), 8000
                        )
                    if tool_calls:
                        assistant_message["tool_calls"] = [
                            _bounded_tool_call(call) for call in tool_calls
                        ]
                    self._messages.append(assistant_message)
                    trajectory["messages"].append(
                        {
                            **assistant_message,
                            "tool_calls": tool_calls or None,
                            "finish_reason": choice.get("finish_reason"),
                        }
                    )
                    step_record: dict[str, Any] = {
                        "step": step_number,
                        "timestamp": _utc_now(),
                        "elapsed_sec": round(self._elapsed(), 1),
                        "phase": self._phase,
                        "finish_reason": choice.get("finish_reason"),
                        "tool_results": [],
                    }
                    if recovered:
                        step_record["format_recovered"] = True
                    trajectory["steps"].append(step_record)

                    if not tool_calls:
                        step_record["format_error"] = "missing_tool_call"
                        self._append(
                            {
                                "role": "user",
                                "content": NO_TOOL_CALL_MESSAGE.format(
                                    finish_reason=str(choice.get("finish_reason") or "")
                                ),
                            }
                        )
                        self._save_trajectory(trajectory)
                        continue

                    finished = False
                    for tool_call in tool_calls:
                        tool_call_id = str(tool_call.get("id") or "missing-id")
                        function = tool_call.get("function") or {}
                        function_name = str(function.get("name") or "")
                        raw_arguments = function.get("arguments") or "{}"
                        try:
                            arguments = (
                                json.loads(raw_arguments)
                                if isinstance(raw_arguments, str)
                                else raw_arguments
                            )
                            if not isinstance(arguments, dict):
                                raise TypeError("arguments must be a JSON object")
                        except (json.JSONDecodeError, TypeError) as exc:
                            tool_output = (
                                f"Tool error: could not parse arguments as a JSON object ({exc}). "
                                "Call the tool again with valid JSON arguments."
                            )
                        else:
                            if finished:
                                tool_output = "Not executed: the task was already submitted."
                            else:
                                tool_output, finished = await self._dispatch(
                                    environment, function_name, arguments
                                )
                        tool_message = {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "name": function_name or "bash",
                            "content": tool_output + self._time_footer(step_number),
                        }
                        self._append(tool_message)
                        step_record["tool_results"].append(tool_message)

                    self._save_trajectory(trajectory)
                    if finished:
                        final_answer = str(raw_message.get("content") or reasoning_content or "")
                        trajectory["stop_reason"] = "submitted"
                        break
                else:
                    trajectory["stop_reason"] = "max_steps"
        except Exception as exc:
            trajectory["stop_reason"] = "error"
            trajectory["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # Always leave a gradable working tree, however the loop ended.
            try:
                await asyncio.wait_for(self._cleanup(environment), timeout=90)
            except BaseException as exc:  # noqa: BLE001 - includes cancellation
                trajectory["cleanups"].append({"final_error": f"{type(exc).__name__}: {exc}"})
            trajectory["finished_at"] = _utc_now()
            trajectory["elapsed_sec"] = round(self._elapsed(), 1)
            trajectory["memory"] = self._memory.snapshot()
            self._save_trajectory(trajectory)
            tmp.cleanup()
            usage = trajectory["usage"]
            context.n_input_tokens = usage["prompt_tokens"]
            context.n_output_tokens = usage["completion_tokens"]
            context.n_cache_tokens = usage["cached_tokens"]
            context.cost_usd = 0.0
            context.metadata = {
                "steps": len(trajectory["steps"]),
                "stop_reason": trajectory["stop_reason"],
                "elapsed_sec": trajectory["elapsed_sec"],
                "compactions": len(trajectory["compactions"]),
                "final_answer": _truncate(final_answer, 4000),
            }


def _elided(message: dict[str, Any]) -> dict[str, Any]:
    content = str(message.get("content") or "")
    if len(content) <= _ELIDE_HEAD_CHARS * 2:
        return message
    return {
        **message,
        "content": content[:_ELIDE_HEAD_CHARS]
        + f"\n... [old output elided, {len(content)} characters; run the command again if you need it]",
    }


_TOOL_CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_XML_FUNCTION = re.compile(r"<function=([\w.-]+)>\s*(.*?)\s*(?:</function>|$)", re.S)
_XML_PARAMETER = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.S)
_TOOL_SCHEMAS = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in TOOLS}


def _text_tool_calls(content: str, step: int) -> list[dict[str, Any]]:
    """Recover tool calls that the server's parser left in the message text.

    Handles the Hermes JSON form (<tool_call>{"name": ..., "arguments": ...})
    and the Qwen3-Coder XML form (<function=name><parameter=p>v</parameter>).
    """
    calls: list[tuple[str, dict[str, Any]]] = []
    blocks = _TOOL_CALL_BLOCK.findall(content) or ([content] if "<function=" in content else [])
    for block in blocks:
        if block.lstrip().startswith("{"):
            try:
                data = json.loads(block)
            except json.JSONDecodeError:
                continue
            args = data.get("arguments", data.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if isinstance(data.get("name"), str) and isinstance(args, dict):
                calls.append((data["name"], args))
            continue
        for name, body in _XML_FUNCTION.findall(block):
            schema = _TOOL_SCHEMAS.get(name, {})
            args = {}
            for key, value in _XML_PARAMETER.findall(body):
                if schema.get(key, {}).get("type", "string") != "string":
                    try:
                        value = json.loads(value)
                    except json.JSONDecodeError:
                        pass
                args[key] = value
            calls.append((name, args))
    return [
        {
            "id": f"text-{step}-{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }
        for i, (name, args) in enumerate(calls)
        if name in _TOOL_SCHEMAS
    ]


def _bounded_tool_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    """Copy of a tool call whose long string arguments are capped for history."""
    bounded = dict(tool_call)
    function = dict(bounded.get("function") or {})
    raw = function.get("arguments")
    if isinstance(raw, str) and len(raw) > 8000:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            function["arguments"] = json.dumps(_cap_strings(parsed, 4000), ensure_ascii=False)
        else:
            function["arguments"] = json.dumps({"command": _truncate(raw, 4000)})
    bounded["function"] = function
    return bounded
