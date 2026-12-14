"""Harbor's Antigravity CLI (agy) agent with a mounted binary, resumed whenever it ends its turn.

`agy --prompt` returns as soon as the model answers without a tool call, but the tasks are
continuing research with no end point. This subclass appends a loop to the run command: each time
agy ends, the most recent conversation is continued (`--continue`) with CONTINUE_PROMPT. The prompt
says nothing about time; Harbor's agent timeout still ends the run. Three consecutive continuations
that end within MIN_TURN_SECONDS stop the loop (an auth, quota or CLI error would otherwise spin).
A quick exit is often a per-minute quota error (429) on a shared Gemini project, so the loop waits
QUICK_EXIT_WAIT_SECONDS x the number of consecutive quick exits before continuing.

Harbor's installer downloads agy inside the task container, which has no network. This subclass
instead uses a host agy binary mounted read-only at /usr/local/bin/agy (the runner's AGY_BIN).

    -a harbor_ext.antigravity_continue:ContinuingAntigravity -m google/<gemini model>

Auth comes from a Gemini API key or a dedicated agy OAuth cache.

Optional, off by default (see trial_options.py): a separate submission-only window after the
research time.
"""
import os
from pathlib import Path
import re
import shlex

from harbor.agents.installed.antigravity_cli import AntigravityCli

from harbor_ext import budget, submission_prompt, trial_options

CONTINUE_PROMPT = (
    "Continue the research. There is no end point: pick up from your research notes and the latest "
    "results, run the next experiment, and keep the submission up to date with the strongest "
    "replayable candidate."
)
MIN_TURN_SECONDS = 120
MAX_QUICK_EXITS = 3
QUICK_EXIT_WAIT_SECONDS = 90
_RUN = re.compile(r"(\$HOME/\.local/bin/agy --dangerously-skip-permissions .*?)--prompt=.*? 2>/logs/agent/", re.S)
_OAUTH_CACHE = '"$HOME/.gemini/antigravity-cli/antigravity-oauth-token"'


class ContinuingAntigravity(AntigravityCli):
    @staticmethod
    def name() -> str:
        return "antigravity-cli"

    def _find_api_key(self):
        return None if os.environ.get("AGY_OAUTH_FILE") else super()._find_api_key()

    def _use_adc_auth(self):
        return False if os.environ.get("AGY_OAUTH_FILE") else super()._use_adc_auth()

    def _resolve_api_key(self):
        # Harbor 0.23 constructs the API-key environment even with a cached CLI login.
        return "" if os.environ.get("AGY_OAUTH_FILE") else super()._resolve_api_key()

    async def install(self, environment) -> None:
        await self.exec_as_agent(
            environment,
            command='mkdir -p "$HOME/.local/bin" && ln -sf /usr/local/bin/agy "$HOME/.local/bin/agy" '
                    '&& "$HOME/.local/bin/agy" --version',
        )
        oauth_file = os.environ.get("AGY_OAUTH_FILE")
        if oauth_file:
            await self._install_oauth(environment, Path(oauth_file))

    async def _install_oauth(self, environment, oauth_file):
        created = await self.exec_as_agent(environment, command="mktemp /tmp/frontier-agy-oauth.XXXXXXXX")
        remote = (created.stdout or "").strip()
        if not re.fullmatch(r"/tmp/frontier-agy-oauth\.[a-zA-Z0-9]+", remote):
            raise budget.AccountingError("could not prepare Antigravity OAuth cache")
        try:
            await environment.upload_file(oauth_file, remote)
            owner = environment.default_user
            chown = f"chown -- {shlex.quote(str(owner))} {remote} && " if owner is not None else ""
            await self.exec_as_root(environment, command=f"{chown}chmod 600 {remote}")
            await self.exec_as_agent(
                environment,
                command=(f'test ! -e {_OAUTH_CACHE} && mkdir -p -m 700 "$HOME/.gemini/antigravity-cli" '
                         f"&& install -m600 -- {remote} {_OAUTH_CACHE}"),
            )
        finally:
            await self.exec_as_root(environment, command=f"rm -f -- {remote}")

    async def run(self, instruction, environment, context):
        try:
            return await super().run(submission_prompt.augment(instruction), environment, context)
        finally:
            if os.environ.get("AGY_OAUTH_FILE"):
                await self.exec_as_agent(environment, command=f"rm -f -- {_OAUTH_CACHE}")

    def _with_resume_loop(self, command: str) -> str:
        match = _RUN.search(command)
        if not match or "--continue" in command or not command.rstrip().endswith("exit $rc"):
            return command
        flags = match.group(1)
        err, stream = self._STDERR_LOG_FILENAME, self._STREAM_LOG_FILENAME
        def resumed(prompt):
            return (f"{flags}--continue --prompt={shlex.quote(prompt)} "
                    f"2>>/logs/agent/{err} </dev/null | stdbuf -oL tee -a /logs/agent/{stream}")
        resume = resumed(CONTINUE_PROMPT)
        first = command.rstrip()[: -len("exit $rc")]
        if trial_options.grace() is not None:
            script = (
                f"{first}\n"
                "quick=0; turn=1\n"
                f"while {trial_options.loop_guard()}[ $quick -lt {MAX_QUICK_EXITS} ]; do\n"
                "  turn=$((turn+1)); start=$(date +%s)\n"
                '  echo "{\\"type\\":\\"harbor.resume\\",\\"turn\\":$turn}" >&2\n'
                f"  {resume}\n"
                f"  if [ $(( $(date +%s) - start )) -lt {MIN_TURN_SECONDS} ]; then quick=$((quick+1)); "
                f"sleep $((quick * {QUICK_EXIT_WAIT_SECONDS})); else quick=0; fi\n"
                "done\n"
            )
            return trial_options.with_grace(script, resumed(trial_options.submit_prompt()))
        return (
            f"{first}\n"
            "quick=0; turn=1\n"
            f"while [ $quick -lt {MAX_QUICK_EXITS} ]; do\n"
            "  turn=$((turn+1)); start=$(date +%s)\n"
            '  echo "{\\"type\\":\\"harbor.resume\\",\\"turn\\":$turn}" >&2\n'
            f"  {resume}\n"
            f"  if [ $(( $(date +%s) - start )) -lt {MIN_TURN_SECONDS} ]; then quick=$((quick+1)); "
            f"sleep $((quick * {QUICK_EXIT_WAIT_SECONDS})); else quick=0; fi\n"
            "done\n"
            "exit 0\n"
        )

    async def exec_as_agent(self, environment, command, *args, **kwargs):
        if os.environ.get("AGY_OAUTH_FILE") and kwargs.get("env"):
            kwargs["env"] = {key: value for key, value in kwargs["env"].items()
                             if key not in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GEMINI_BASE_URL")}
        output = f"/logs/agent/{self._STREAM_LOG_FILENAME}"
        if budget.enabled() and (f"tee {output}" in command
                                 or command.startswith("$HOME/.local/bin/agy --dangerously-skip-permissions ")):
            match = _RUN.search(command)
            if not match or match.start() != 0 or not command.rstrip().endswith("exit $rc"):
                raise budget.AccountingError("unexpected Harbor Antigravity command in budget mode")
            flags = match.group(1)
            timeout = f"--print-timeout {self._PRINT_TIMEOUT} "
            if "--output-format stream-json " not in flags or timeout not in flags:
                raise budget.AccountingError("Antigravity budget requires supervised stream-json output")
            supervised = flags.replace(timeout, "--print-timeout 0s --disable-slash-commands ", 1)
            resume = (
                f"{supervised}--continue --prompt={shlex.quote(CONTINUE_PROMPT)} "
                f"2>>/logs/agent/{self._STDERR_LOG_FILENAME} </dev/null | stdbuf -oL tee -a {output}"
            )
            first = supervised + command[len(flags):]
            command = await budget.wrap(environment, "antigravity", first, resume, output)
            return await super().exec_as_agent(environment, command, *args, **kwargs)
        return await super().exec_as_agent(environment, self._with_resume_loop(command), *args, **kwargs)
