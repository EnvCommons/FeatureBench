"""OpenReward environment for FeatureBench."""
import base64
import json
import os
import re
from enum import Enum
from pathlib import Path

import pandas as pd
from openreward import AsyncOpenReward, SandboxSettings
from openreward.environments import Environment, Server, terminal, tool
from openreward.environments.types import Blocks, JSONObject, TextBlock, ToolOutput
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

DATA_DIR = Path(os.getenv("DATA_DIR", "/orwd_data"))
if not DATA_DIR.exists():
    DATA_DIR = Path("data")

_TASK_COLUMNS = [
    "instance_id", "repo", "base_commit", "patch", "test_patch",
    "problem_statement", "image_name", "FAIL_TO_PASS", "PASS_TO_PASS",
    "repo_settings",
]

_splits: dict[str, list[JSONObject]] = {}
for _split_name in ("lite", "full"):
    _path = DATA_DIR / f"{_split_name}.parquet"
    if not _path.exists():
        continue
    _df = pd.read_parquet(str(_path), columns=_TASK_COLUMNS)
    _tasks = _df.to_dict(orient="records")
    for i, t in enumerate(_tasks):
        t["id"] = t["instance_id"]
        # Normalise numpy arrays → lists
        t["FAIL_TO_PASS"] = list(t["FAIL_TO_PASS"])
        t["PASS_TO_PASS"] = list(t["PASS_TO_PASS"])
    _splits[_split_name] = _tasks
    print(f"Loaded {len(_tasks)} tasks for split '{_split_name}' from {_path}")


# ---------------------------------------------------------------------------
# Parsed task / settings models
# ---------------------------------------------------------------------------

class RepoSettings(BaseModel):
    test_cmd: str = "pytest -rA -p no:cacheprovider --color=no"
    timeout_run: int = 600
    timeout_one: int = 10

    class Config:
        extra = "ignore"  # many fields we don't need


class TaskSpec(BaseModel):
    instance_id: str
    repo: str
    base_commit: str
    patch: str
    test_patch: str
    problem_statement: str
    image_name: str
    FAIL_TO_PASS: list[str]
    PASS_TO_PASS: list[str]
    repo_settings: str  # raw JSON string

    def parsed_settings(self) -> RepoSettings:
        return RepoSettings.model_validate(json.loads(self.repo_settings))


# ---------------------------------------------------------------------------
# Pytest log parser
# ---------------------------------------------------------------------------

class TestStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"
    XFAIL = "XFAIL"


_ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _strip_ansi(s: str) -> str:
    return _ANSI_RE.sub("", s).strip()


def parse_log_pytest(log: str) -> dict[str, str]:
    """Parse pytest -rA short test summary output into a test→status map."""
    test_status_map: dict[str, str] = {}
    for line in log.split("\n"):
        line = _strip_ansi(line)
        if any(line.startswith(x.value) for x in TestStatus):
            if line.startswith(TestStatus.FAILED.value):
                line = line.replace(" - ", " ")
            parts = line.split()
            if len(parts) >= 2:
                test_status_map[parts[1]] = parts[0]
    return test_status_map


# ---------------------------------------------------------------------------
# Tool input models
# ---------------------------------------------------------------------------

ENVIRONMENT_NAME = "GeneralReasoning/FeatureBench"
WORKDIR = "/testbed"
CONDA_PREFIX = "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && "


class BashInput(BaseModel, extra="forbid"):
    """Input for bash command execution."""
    command: str = Field(..., description="Bash command to run in the container")
    description: str = Field(..., description="Why I'm running this command")


class StrReplaceInput(BaseModel, extra="forbid"):
    """Input for string replacement in files."""
    path: str = Field(..., description="Path to the file to edit")
    old_str: str = Field(..., description="String to replace (must be unique in file)")
    new_str: str = Field(default="", description="String to replace with (empty to delete)")
    description: str = Field(..., description="Why I'm making this edit")


class ViewInput(BaseModel, extra="forbid"):
    """Input for viewing files and directories."""
    path: str = Field(..., description="Absolute path to file or directory")
    view_range: tuple[int, int] | None = Field(
        default=None,
        description="Optional line range [start, end]. Lines indexed from 1. Use [start, -1] for start to EOF."
    )
    description: str = Field(..., description="Why I need to view this")


class CreateFileInput(BaseModel, extra="forbid"):
    """Input for creating new files."""
    description: str = Field(..., description="Why I'm creating this file")
    path: str = Field(..., description="Path to the file to create")
    file_text: str = Field(..., description="Content to write to the file")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _text_output(text: str, finished: bool = False) -> ToolOutput:
    return ToolOutput(blocks=[TextBlock(text=text)], finished=finished)


def _shell_quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class FeatureBench(Environment):
    """OpenReward environment for FeatureBench feature-development tasks."""

    def __init__(self, task_spec: JSONObject, secrets: dict[str, str] = {}) -> None:
        super().__init__(task_spec)
        self.parsed = TaskSpec.model_validate(task_spec)
        self.settings = self.parsed.parsed_settings()

        self.or_client = AsyncOpenReward(api_key=secrets.get("api_key"))
        self.sandbox_settings = SandboxSettings(
            environment=ENVIRONMENT_NAME,
            image=self.parsed.image_name,
            machine_size="2:4",
        )
        self.sandbox = self.or_client.sandbox(self.sandbox_settings)

    # ----- splits / tasks -----

    @classmethod
    def list_splits(cls) -> list[str]:
        return list(_splits.keys())

    @classmethod
    def list_tasks(cls, split: str) -> list[JSONObject]:
        if split not in _splits:
            raise ValueError(f"Unknown split: {split!r}. Available: {list(_splits.keys())}")
        return _splits[split]

    # ----- lifecycle -----

    async def setup(self) -> None:
        await self.sandbox.start()

        # Configure git
        await self.sandbox.run(
            f"{CONDA_PREFIX}cd {WORKDIR} && "
            "git config --global --add safe.directory '*' && "
            "git config user.email 'agent@openreward.dev' && "
            "git config user.name 'Agent'"
        )

        # Checkout base commit (pre-feature state)
        await self.sandbox.run(
            f"{CONDA_PREFIX}cd {WORKDIR} && "
            f"git checkout {_shell_quote(self.parsed.base_commit)} 2>&1"
        )

        # Clean untracked files from image build process
        await self.sandbox.run(
            f"{CONDA_PREFIX}cd {WORKDIR} && git clean -fd 2>&1"
        )

        # Scrub git history so agent can't peek at the feature commit
        await self.sandbox.run(
            f"{CONDA_PREFIX}cd {WORKDIR} && "
            "git reflog expire --expire=now --all && "
            "git gc --prune=now --quiet"
        )

    async def teardown(self) -> None:
        await self.sandbox.stop()

    def get_prompt(self) -> Blocks:
        text = (
            f"You are a software engineer working on the repository **{self.parsed.repo}**.\n\n"
            f"## Feature Request\n\n{self.parsed.problem_statement}\n\n"
            f"## Instructions\n\n"
            f"The repository is cloned at `{WORKDIR}` and checked out to the commit "
            f"before this feature was implemented. Your task is to implement the requested "
            f"feature so that the test suite passes.\n\n"
            f"Use the available tools to explore the codebase, understand the architecture, "
            f"and make edits. When you have implemented the feature, reply with an ordinary "
            f"message (no tool call) to finish. The environment will then restore the test "
            f"files, run the test suite, and score you.\n\n"
            f"Do NOT modify or create test files — only implement the feature in the source code."
        )
        return [TextBlock(text=text)]

    # ----- tools -----

    async def _run(self, cmd: str, timeout: int = 120) -> tuple[str, int]:
        """Run a command in the sandbox with conda activation."""
        full_cmd = f"{CONDA_PREFIX}cd {WORKDIR} && {cmd}"
        res = await self.sandbox.run(full_cmd, timeout=timeout)
        if hasattr(res, "output"):
            return res.output, res.return_code
        return res[0], res[1]

    @tool
    async def bash(self, input: BashInput) -> ToolOutput:
        """Run a bash command in the container."""
        output, exit_code = await self._run(input.command)
        s = output if output else "(no output)"
        return _text_output(f"{s}\nExit code: {exit_code}")

    @tool
    async def str_replace(self, input: StrReplaceInput) -> ToolOutput:
        """Replace a unique string in a file with another string."""
        output, exit_code = await self._run(f"cat -- {_shell_quote(input.path)}")
        if exit_code != 0:
            s = output if output else "(no output)"
            return _text_output(f"{s}\nExit code: {exit_code}")

        content = output
        count = content.count(input.old_str)
        if count == 0:
            return _text_output(f"Error: The string to replace was not found in {input.path}\nExit code: 1")
        if count > 1:
            return _text_output(
                f"Error: The string to replace appears {count} times in {input.path}. "
                f"It must be unique.\nExit code: 1"
            )

        new_content = content.replace(input.old_str, input.new_str, 1)
        encoded = base64.b64encode(new_content.encode("utf-8")).decode("ascii")
        del content, new_content
        write_output, write_code = await self._run(
            f"echo '{encoded}' | base64 -d > {_shell_quote(input.path)}"
        )
        del encoded

        s = write_output if write_output else f"Successfully replaced string in {input.path}"
        return _text_output(f"{s}\nExit code: {write_code}")

    @tool
    async def view(self, input: ViewInput) -> ToolOutput:
        """View file contents or directory listings."""
        res_output, _ = await self._run(
            f"test -d {_shell_quote(input.path)} && echo 'dir' || echo 'file'"
        )
        is_dir = res_output.strip() == "dir"

        if is_dir:
            cmd = (
                f"find {_shell_quote(input.path)} -maxdepth 2 "
                f"-not -path '*/\\.*' -not -path '*/node_modules/*' | head -100"
            )
        else:
            if input.view_range:
                start, end = input.view_range
                if end == -1:
                    cmd = f"cat -n {_shell_quote(input.path)} | tail -n +{start}"
                else:
                    cmd = f"cat -n {_shell_quote(input.path)} | sed -n '{start},{end}p'"
            else:
                cmd = f"cat -n {_shell_quote(input.path)}"

        output, exit_code = await self._run(cmd)

        if len(output) > 16000:
            lines = output.split("\n")
            mid = len(lines) // 2
            keep = mid // 2
            output = (
                "\n".join(lines[:keep])
                + f"\n\n... [truncated {len(lines) - 2 * keep} lines] ...\n\n"
                + "\n".join(lines[-keep:])
            )

        s = output if output else "(no output)"
        return _text_output(f"{s}\nExit code: {exit_code}")

    @tool
    async def create_file(self, input: CreateFileInput) -> ToolOutput:
        """Create a new file with the specified content."""
        parent_dir = "/".join(input.path.rsplit("/", 1)[:-1])
        if parent_dir:
            await self._run(f"mkdir -p {_shell_quote(parent_dir)}")

        encoded = base64.b64encode(input.file_text.encode("utf-8")).decode("ascii")
        write_cmd = f"echo '{encoded}' | base64 -d > {_shell_quote(input.path)}"
        del encoded
        output, exit_code = await self._run(write_cmd)

        s = output if output else f"Successfully created {input.path}"
        return _text_output(f"{s}\nExit code: {exit_code}")

    @terminal
    @tool
    async def submit(self) -> ToolOutput:
        """Grade the sandbox state (assistant message is discarded).

        Restores the test files (undoes any agent modifications) and runs the
        FAIL_TO_PASS and PASS_TO_PASS test suites; reward is 1.0 iff both pass.
        """
        test_cmd = self.settings.test_cmd
        timeout_one = self.settings.timeout_one
        timeout_run = self.settings.timeout_run
        f2p_files = self.parsed.FAIL_TO_PASS
        p2p_files = self.parsed.PASS_TO_PASS

        # 1. Reset F2P test files to base_commit state (undo any agent modifications)
        #    then apply test_patch to get correct test files
        for f in f2p_files:
            # Remove agent's version, then restore base_commit version if it existed
            await self._run(
                f"rm -f {_shell_quote(f)} && "
                f"git checkout {_shell_quote(self.parsed.base_commit)} -- {_shell_quote(f)} 2>/dev/null; true"
            )

        # Apply test_patch
        test_patch_encoded = base64.b64encode(
            self.parsed.test_patch.encode("utf-8")
        ).decode("ascii")
        await self._run(f"echo '{test_patch_encoded}' | base64 -d > /tmp/test_patch.diff")
        del test_patch_encoded

        apply_output, apply_code = await self._run("git apply /tmp/test_patch.diff")
        if apply_code != 0:
            apply_output, apply_code = await self._run("git apply --3way /tmp/test_patch.diff")
            if apply_code != 0:
                return ToolOutput(
                    blocks=[TextBlock(text=f"Failed to apply test patch:\n{apply_output}")],
                    reward=0.0,
                    finished=True,
                )

        # 2. Run FAIL_TO_PASS tests
        f2p_file_args = " ".join(_shell_quote(f) for f in f2p_files)
        f2p_cmd = f"{test_cmd} --timeout={timeout_one} {f2p_file_args}"
        f2p_output, f2p_exit = await self._run(f2p_cmd, timeout=timeout_run)

        # Parse F2P results
        f2p_results = parse_log_pytest(f2p_output)
        f2p_total = len(f2p_results) if f2p_results else 0
        f2p_passed = sum(
            1 for s in f2p_results.values()
            if s in (TestStatus.PASSED.value, TestStatus.XFAIL.value)
        )
        f2p_success = f2p_exit == 0

        # 3. Run PASS_TO_PASS tests (if any)
        p2p_success = True
        p2p_total = 0
        p2p_passed = 0
        p2p_output = ""

        if p2p_files:
            p2p_file_args = " ".join(_shell_quote(f) for f in p2p_files)
            p2p_cmd = f"{test_cmd} --timeout={timeout_one} {p2p_file_args}"
            p2p_output, p2p_exit = await self._run(p2p_cmd, timeout=timeout_run)

            p2p_results = parse_log_pytest(p2p_output)
            p2p_total = len(p2p_results) if p2p_results else 0
            p2p_passed = sum(
                1 for s in p2p_results.values()
                if s in (TestStatus.PASSED.value, TestStatus.XFAIL.value)
            )
            p2p_success = p2p_exit == 0

        # 4. Compute reward
        resolved = f2p_success and p2p_success
        reward = 1.0 if resolved else 0.0
        f2p_pass_rate = round(f2p_passed / f2p_total, 4) if f2p_total > 0 else 0.0

        # Build summary
        summary_parts = [
            f"FAIL_TO_PASS: {f2p_passed}/{f2p_total} tests passed (exit code {f2p_exit})",
        ]
        if p2p_files:
            summary_parts.append(
                f"PASS_TO_PASS: {p2p_passed}/{p2p_total} tests passed (exit code {p2p_exit})"
            )
        summary_parts.append(f"Resolved: {resolved}")
        summary_parts.append(f"Reward: {reward}")
        summary = "\n".join(summary_parts)

        return ToolOutput(
            blocks=[TextBlock(text=summary)],
            metadata={
                "resolved": resolved,
                "f2p_pass_rate": f2p_pass_rate,
                "f2p_passed": f2p_passed,
                "f2p_total": f2p_total,
                "p2p_passed": p2p_passed,
                "p2p_total": p2p_total,
            },
            reward=reward,
            finished=True,
        )


if __name__ == "__main__":
    Server(environments=[FeatureBench]).run()
