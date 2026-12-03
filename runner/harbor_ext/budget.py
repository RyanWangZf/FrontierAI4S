"""Optional trial-scoped API budget supervisor. Python stdlib, Linux task container.

The controller runs outside /workspace, wraps the existing Harbor commands, and
never grants the agent another invocation after cutoff. This is observable,
list-price-equivalent accounting, not an adversarial or provider billing cap.
"""
from __future__ import annotations

import argparse
import ctypes
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

PRICE_VERSION = "openai-standard-2026-12-03-30m"
PRICE_SOURCE = "https://developers.openai.com/api/docs/pricing"
# USD per million tokens: uncached input, cached input, 30m cache write, output.
# Standard short context; >272k input doubles input/cache and multiplies output by 1.5.
RATES = {
    "gpt-6-astra": ("10", "1", "12.5", "50"),
    "gpt-6.1-sol": ("2", "0.1", "2.5", "10"),
    "gpt-6.1-terra": ("1", "0.05", "1.25", "5"),
    "gpt-6.2-astra": ("8", "0.4", "10", "40"),
    "gpt-6.2-sol": ("2", "0.1", "2.5", "10"),
}
CLAUDE_MODELS = {"claude-fable-5-2", "claude-opus-5-5"}
CODEX_VERSION = "0.160.1"
CLAUDE_VERSION = "2.1.319"
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
                "output_tokens", "reasoning_output_tokens")
ZERO = Decimal(0)
REMOTE = "/tmp/frontierai4s-api-budget.py"


class AccountingError(RuntimeError):
    pass


def decimal(value, name, *, allow_zero=False):
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise AccountingError(f"{name} must be a finite number") from exc
    if not d.is_finite() or d < 0 or (d == 0 and not allow_zero):
        raise AccountingError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return d


def model_id(model):
    return model.split("/")[-1]


def constraints(kind, model, budget, hours, grace="0", headroom="", codex_version=CODEX_VERSION):
    """Resolve legacy time default only when no API budget is specified."""
    if budget:
        limit = decimal(budget, "API_BUDGET_USD")
        reserve = decimal(headroom, "API_BUDGET_HEADROOM_USD", allow_zero=True) if headroom else limit * Decimal(".05")
        if reserve >= limit:
            raise AccountingError("API_BUDGET_HEADROOM_USD must be less than API_BUDGET_USD")
        if decimal(grace, "GRACE_SECONDS", allow_zero=True) != 0:
            raise AccountingError("Budget mode requires GRACE_SECONDS=0")
        if kind == "codex":
            if model_id(model) not in RATES or codex_version != CODEX_VERSION:
                raise AccountingError("Budget mode requires a priced Codex model and Codex " + CODEX_VERSION)
        elif kind == "claude-code":
            if model_id(model) not in CLAUDE_MODELS:
                raise AccountingError("Budget mode requires a supported Claude Code model")
        else:
            raise AccountingError("API budget is supported only for codex and claude-code")
    else:
        if headroom:
            raise AccountingError("API_BUDGET_HEADROOM_USD requires API_BUDGET_USD")
        limit = reserve = None
        hours = hours or "24"
    seconds = None
    if hours:
        seconds = int(decimal(hours, "HOURS") * 3600)
        if seconds < 1:
            raise AccountingError("HOURS must be at least one second")
    return limit, reserve, seconds


def token_vector(usage, *, require_total=True):
    if not isinstance(usage, dict):
        raise AccountingError("missing token usage")
    v = {}
    for k in TOKEN_FIELDS:
        n = usage.get(k)
        if type(n) is not int or n < 0:
            raise AccountingError("invalid or missing token category: " + k)
        v[k] = n
    i, c, w, o, reason = (v[k] for k in TOKEN_FIELDS)
    if c + w > i or reason > o:
        raise AccountingError("inconsistent token categories")
    if require_total and usage.get("total_tokens") != i + o:
        raise AccountingError("inconsistent total_tokens")
    for k, value in usage.items():
        if k not in (*TOKEN_FIELDS, "total_tokens") and k.endswith("_tokens") and value:
            raise AccountingError("unknown nonzero token category: " + k)
    return v


def token_cost(model, usage):
    model = model_id(model)
    if model not in RATES:
        raise AccountingError("unpriced model: " + model)
    i, c, w, o, _ = (usage[k] for k in TOKEN_FIELDS)
    a, b, d, e = map(Decimal, RATES[model])
    if i > 272000:
        a, b, d, e = a * 2, b * 2, d * 2, e * Decimal("1.5")
    return ((i-c-w)*a + c*b + w*d + o*e) / 1000000


def enabled():
    return bool(os.environ.get("HARBOR_API_BUDGET_USD"))


async def wrap(environment, kind, first, resume, output):
    """Upload this standalone supervisor and wrap the original first/resume commands."""
    if not enabled():
        raise AccountingError("budget controller not configured")
    await environment.upload_file(Path(__file__).resolve(), REMOTE)
    config = {
        "kind": kind,
        "first": first,
        "resume": resume,
        "output": output,
        "budget": os.environ["HARBOR_API_BUDGET_USD"],
        "headroom": os.environ.get("HARBOR_API_BUDGET_HEADROOM_USD", ""),
        "seconds": os.environ.get("HARBOR_BUDGET_SECONDS", ""),
        "model": os.environ["HARBOR_BUDGET_MODEL"],
        "trial": os.environ["HARBOR_BUDGET_TRIAL"],
        "auth_mode": os.environ["HARBOR_BUDGET_AUTH_MODE"],
    }
    return "python3 " + shlex.quote(REMOTE) + " supervise " + shlex.quote(json.dumps(config))


def tee_path(command):
    try:
        path = shlex.split(command.rsplit("| tee ", 1)[1])
    except (IndexError, ValueError) as exc:
        raise AccountingError("unsupported Harbor agent output command") from exc
    if len(path) != 1 or not path[0].startswith("/logs/"):
        raise AccountingError("unexpected Harbor agent log path")
    return path[0]


class Tail:
    """Incremental JSONL reader. Never advance past a partial line."""
    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0
        self.identity = None

    def read(self, *, final=False, strict=True):
        if not self.path.exists():
            if self.identity is not None:
                raise AccountingError("usage log disappeared: " + self.path.name)
            return
        with self.path.open("rb") as f:
            st = os.fstat(f.fileno())
            identity = (st.st_dev, st.st_ino)
            if self.identity not in (None, identity) or st.st_size < self.offset:
                raise AccountingError("usage log was replaced or truncated: " + self.path.name)
            self.identity = identity
            f.seek(self.offset)
            while True:
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    if final and line.strip().startswith(b"{"):
                        raise AccountingError("incomplete final JSONL event: " + self.path.name)
                    break
                self.offset = f.tell()
                try:
                    obj = json.loads(line)
                except (ValueError, UnicodeError) as exc:
                    if strict or line.lstrip().startswith(b"{"):
                        raise AccountingError("malformed usage JSONL: " + self.path.name) from exc
                    continue  # CLI stderr warnings in the tee stream
                if not isinstance(obj, dict):
                    if strict:
                        raise AccountingError("unexpected JSONL event")
                    continue
                yield obj


class Ledger:
    def __init__(self, cfg, directory):
        self.cfg = cfg
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.report = self.directory / "budget.json"
        self.events = self.directory / "budget-usage.jsonl"
        if self.report.exists() or self.events.exists():
            raise AccountingError("budget ledger already exists; use a new trial name")
        self.limit, self.reserve, _ = constraints(cfg["kind"], cfg["model"], cfg["budget"],
                                                  "", headroom=cfg.get("headroom", ""))
        self.threshold = self.limit - self.reserve
        self.cost = ZERO
        self.start = time.monotonic()
        self.epoch = time.time()
        self.turn = 0
        self.version = None
        self.reason = "running"
        self.complete = False
        self.interrupted = False
        self.detail = None
        self.events.touch(exist_ok=False)
        self.write()

    def record(self, increment, **event):
        self.cost += increment
        with self.events.open("a") as f:
            f.write(json.dumps({"epoch": time.time(), "turn": self.turn,
                                "increment_usd": str(increment), "cumulative_usd": str(self.cost),
                                **event}, separators=(",", ":")) + "\n")
            f.flush()
        self.write()

    def write(self):
        kind = self.cfg["kind"]
        data = {
            "schema_version": 1,
            "trial": self.cfg["trial"],
            "agent_kind": kind,
            "model": self.cfg["model"],
            "cli_version": self.version,
            "auth_mode": self.cfg["auth_mode"],
            "price_version": PRICE_VERSION if kind == "codex" else "claude-code-native-" + CLAUDE_VERSION,
            "price_source": PRICE_SOURCE if kind == "codex" else "https://code.claude.com/docs/en/agent-sdk/cost-tracking",
            "price_rates_usd_per_million": RATES if kind == "codex" else None,
            "api_budget_usd": float(self.limit),
            "stop_threshold_usd": float(self.threshold),
            "headroom_usd": float(self.reserve),
            "api_cost_usd": float(self.cost),
            "remaining_usd": float(max(ZERO, self.limit-self.cost)),
            "overshoot_usd": float(max(ZERO, self.cost-self.limit)),
            "constraint_mode": "joint" if self.cfg.get("seconds") else "cost_only",
            "wall_clock_limit_seconds": int(self.cfg["seconds"]) if self.cfg.get("seconds") else None,
            "started_epoch": self.epoch,
            "elapsed_seconds": time.monotonic()-self.start,
            "invocations": self.turn,
            "stop_reason": self.reason,
            "accounting_complete": self.complete,
            "inflight_usage_uncertain": self.interrupted,
            "budget_valid": self.complete and self.cost <= self.limit and self.reason in ("api_budget", "time_limit", "agent_exit"),
            "cost_basis": "estimated list-price-equivalent; not provider-billed cost",
            "detail": self.detail,
        }
        tmp = self.report.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(self.report)


class ClaudeMeter:
    def __init__(self, ledger, output):
        self.ledger = ledger
        self.tail = Tail(output)
        self.session = None
        self.result = None

    def begin(self):
        self.result = None

    def poll(self, final=False):
        for obj in self.tail.read(final=final, strict=False):
            if obj.get("type") != "result":
                continue
            if self.result is not None:
                if obj == self.result:
                    continue
                raise AccountingError("multiple Claude result events in one invocation")
            session = obj.get("session_id")
            if not session or self.session not in (None, session):
                raise AccountingError("Claude session changed across continuation")
            cost = decimal(obj.get("total_cost_usd"), "Claude total_cost_usd", allow_zero=True)
            if cost < self.ledger.cost:
                raise AccountingError("Claude cumulative cost reset")
            usage = obj.get("modelUsage")
            if not isinstance(usage, dict) or not usage:
                raise AccountingError("Claude result lacks per-model usage")
            if cost == ZERO:
                raise AccountingError("Claude returned zero estimated cost")
            # Native pricing is the source of truth for this pinned CLI; its
            # per-model estimate must reconcile with the session estimate.
            if not all(isinstance(v, dict) and "costUSD" in v and v.get("costBasis") == "list"
                       for v in usage.values()):
                raise AccountingError("Claude result has missing or non-list model pricing")
            modeled = sum((decimal(v["costUSD"], "Claude model cost", allow_zero=True)
                           for v in usage.values()), ZERO)
            if abs(modeled-cost) > Decimal("0.00001"):
                raise AccountingError("Claude model costs disagree with result cost")
            self.session = session
            self.result = obj
            self.ledger.record(cost-self.ledger.cost, provider="anthropic",
                               session=session, model_usage=usage,
                               subtype=obj.get("subtype"), native_total_usd=str(cost))

    def finish(self):
        self.poll(final=True)
        if self.result is None:
            raise AccountingError("Claude invocation ended without a cost result")
        return self.result.get("subtype") == "error_max_budget_usd"


class CodexMeter:
    def __init__(self, ledger, output, home):
        self.ledger = ledger
        self.output = Tail(output)
        self.root = Path(home) / "sessions"
        self.rollout = None
        self.thread = None
        self.model = None
        self.total = dict.fromkeys(TOKEN_FIELDS, 0)
        self.first_count = True
        self.summary = None
        self.counts = 0
        self.invocation_counts = 0

    def begin(self):
        self.first_count = True
        self.summary = None
        self.invocation_counts = 0

    def poll(self, final=False):
        paths = sorted(self.root.rglob("rollout-*.jsonl"))
        if len(paths) > 1:
            raise AccountingError("multiple Codex rollout threads in single-agent budget mode")
        if paths:
            if self.rollout is None:
                self.rollout = Tail(paths[0])
            elif self.rollout.path != paths[0]:
                raise AccountingError("Codex rollout identity changed")
            for obj in self.rollout.read(final=final):
                payload = obj.get("payload") or {}
                if obj.get("type") == "session_meta":
                    thread = payload.get("id")
                    if not thread or self.thread not in (None, thread):
                        raise AccountingError("missing or changed Codex thread identity")
                    self.thread = thread
                elif obj.get("type") == "turn_context":
                    model = payload.get("model")
                    if not isinstance(model, str) or model_id(model) not in RATES:
                        raise AccountingError("missing or unpriced Codex turn model")
                    if payload.get("service_tier") not in (None, "default", "standard", "auto"):
                        raise AccountingError("unsupported Codex service tier")
                    self.model = model_id(model)
                elif obj.get("type") == "event_msg" and payload.get("type") == "model_reroute":
                    raise AccountingError("Codex model rerouted; cannot attribute all API usage")
                elif obj.get("type") == "event_msg" and payload.get("type") == "token_count":
                    info = payload.get("info")
                    if not info:
                        continue  # rate-limit-only notification
                    self.observe(info)
        elif self.rollout is not None:
            raise AccountingError("Codex rollout disappeared")
        for obj in self.output.read(final=final, strict=False):
            if obj.get("type") == "turn.completed":
                if self.summary is not None:
                    raise AccountingError("multiple Codex completion summaries in one invocation")
                self.summary = token_vector(obj.get("usage"), require_total=False)

    def observe(self, info):
        current = token_vector(info.get("total_token_usage"))
        last = token_vector(info.get("last_token_usage"))
        if current == self.total:
            return  # repeated cumulative event
        delta = {k: current[k]-self.total[k] for k in TOKEN_FIELDS}
        reset = False
        # A new invocation can restore the previous cumulative counter or start at
        # zero. Accept an invocation-local reset only when the first nonduplicate
        # total is exactly its provider-reported last request. Never reset mid-turn.
        if delta != last:
            if self.first_count and current == last:
                delta = current
                reset = True
            else:
                raise AccountingError("Codex counter discontinuity or missing per-call usage")
        if any(n < 0 for n in delta.values()):
            raise AccountingError("Codex cumulative counter decreased")
        if not self.thread or not self.model:
            raise AccountingError("Codex usage has no thread/model attribution")
        self.total = current
        self.first_count = False
        self.counts += 1
        self.invocation_counts += 1
        self.ledger.record(token_cost(self.model, delta), provider="openai", thread=self.thread,
                           model=self.model, usage=delta, native_total=current, counter_reset=reset)

    def finish(self, interrupted=False):
        self.poll(final=True)
        if self.invocation_counts == 0:
            raise AccountingError("Codex invocation has no new live token usage")
        if self.summary is None:
            if interrupted:
                return
            raise AccountingError("Codex invocation ended without completion usage")
        if self.summary != self.total:
            raise AccountingError("Codex final usage disagrees with live rollout")


def enable_subreaper():
    # Reparent orphaned/double-forked research children to this supervisor.
    # This lets us clean up training jobs without killing unrelated Docker execs.
    if sys.platform != "linux" or ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise AccountingError("Linux child-subreaper setup failed")


def descendants(root):
    parents = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            # /proc/PID/stat contains a parenthesized comm that can contain spaces.
            fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
            parents[int(p.name)] = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
    found = {root}
    while True:
        new = {pid for pid, parent in parents.items() if parent in found}
        if new <= found:
            break
        found.update(new)
    return found - {root}


def stop_children(proc):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        # The group includes the tee pipeline; the subreaper also catches
        # detached or orphaned training processes from prior continuations.
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        for pid in descendants(os.getpid()):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(.5)
    if proc is not None:
        proc.wait(timeout=10)
    # Reap any adopted children without waiting for unrelated processes.
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0] == 0:
                break
        except ChildProcessError:
            break


def check_cli(kind):
    binary, expected = ("codex", CODEX_VERSION) if kind == "codex" else ("claude", CLAUDE_VERSION)
    result = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30, check=True)
    if expected not in (result.stdout + " " + result.stderr).split():
        raise AccountingError(f"budget mode requires {binary} {expected}")
    return expected


def supervise(cfg, *, poll_interval=.5, quick_seconds=120, quick_limit=3):
    directory = Path(cfg["output"]).parent
    ledger = Ledger(cfg, directory)
    proc = None
    meter = None
    quick = 0
    reason = "agent_exit"
    complete = False
    # Signal handlers allow normal finalization when the runner is stopped.
    def interrupted(signum, frame):
        raise AccountingError(f"supervisor interrupted by signal {signum}")

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        enable_subreaper()
        ledger.version = check_cli(cfg["kind"])
        ledger.write()
        if cfg["kind"] == "claude-code":
            meter = ClaudeMeter(ledger, cfg["output"])
        else:
            home = os.environ.get("CODEX_HOME")
            if not home:
                raise AccountingError("Harbor CODEX_HOME missing")
            meter = CodexMeter(ledger, cfg["output"], home)
        output = meter.tail if isinstance(meter, ClaudeMeter) else meter.output
        if output.path.exists():
            raise AccountingError("existing agent output in new budget trial")
        if isinstance(meter, CodexMeter) and list(meter.root.rglob("rollout-*.jsonl")):
            raise AccountingError("pre-existing Codex session in new budget trial")
        deadline = ledger.start + int(cfg["seconds"]) if cfg.get("seconds") else None
        while True:
            if ledger.cost >= ledger.threshold:
                reason, complete = "api_budget", ledger.turn > 0
                break
            if deadline is not None and time.monotonic() >= deadline:
                reason, complete = "time_limit", ledger.turn > 0
                break
            ledger.turn += 1
            ledger.write()
            meter.begin()
            command = cfg["first"] if ledger.turn == 1 else cfg["resume"]
            if cfg["kind"] == "claude-code":
                remaining = format(ledger.threshold-ledger.cost, "f")
                command = command.replace("claude --verbose ", "claude --max-budget-usd " + remaining + " --verbose ", 1)
            if ledger.turn > 1:
                print(json.dumps({"type": "harbor.resume", "turn": ledger.turn}), file=sys.stderr, flush=True)
            started = time.monotonic()
            proc = subprocess.Popen(["bash", "-o", "pipefail", "-c", command], start_new_session=True)
            cutoff = None
            while proc.poll() is None:
                meter.poll()
                if ledger.cost >= ledger.threshold:
                    cutoff = "api_budget"
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    cutoff = "time_limit"
                    break
                # The tee stream and Codex session file must attach before
                # accepting an indefinitely running model invocation.
                if time.monotonic()-started > 60:
                    output = meter.tail if isinstance(meter, ClaudeMeter) else meter.output
                    if not output.path.exists() or (isinstance(meter, CodexMeter) and meter.rollout is None):
                        raise AccountingError("live usage instrumentation did not attach")
                time.sleep(poll_interval)
            if cutoff:
                ledger.interrupted = proc.poll() is None
                stop_children(proc)
            rc = proc.wait()
            if isinstance(meter, ClaudeMeter):
                native_stop = meter.finish()
            else:
                meter.finish(interrupted=bool(cutoff))
                native_stop = False
            if native_stop or ledger.cost >= ledger.threshold:
                reason, complete = "api_budget", True
                break
            if cutoff:
                reason, complete = cutoff, True
                break
            if rc != 0 or (isinstance(meter, ClaudeMeter) and meter.result.get("is_error")):
                raise AccountingError("agent invocation failed after reporting usage")
            if ledger.turn > 1:
                quick = quick + 1 if time.monotonic()-started < quick_seconds else 0
            if quick >= quick_limit:
                reason, complete = "agent_exit", True
                break
    except (AccountingError, OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.SubprocessError) as exc:
        reason, complete = "accounting_error", False
        ledger.detail = str(exc)
        print("[budget] " + str(exc), file=sys.stderr, flush=True)
    finally:
        try:
            stop_children(proc)
        except (OSError, subprocess.SubprocessError) as exc:
            reason, complete = "accounting_error", False
            ledger.detail = "research process cleanup failed: " + str(exc)
        # Record any last emitted complete events, but never resume.
        if meter is not None:
            try:
                meter.poll(final=True)
            except (AccountingError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                reason, complete = "accounting_error", False
                ledger.detail = str(exc)
        ledger.reason, ledger.complete = reason, complete
        ledger.write()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    print(f"[budget] {reason}: ${ledger.cost} / ${ledger.limit}", flush=True)
    return 0 if complete and ledger.cost <= ledger.limit else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    resolve = sub.add_parser("resolve")
    for name in ("kind", "model", "budget", "hours", "grace", "headroom", "codex_version"):
        resolve.add_argument(name)
    run = sub.add_parser("supervise")
    run.add_argument("config")
    check = sub.add_parser("check")
    check.add_argument("report")
    args = parser.parse_args()
    try:
        if args.action == "resolve":
            _, _, seconds = constraints(args.kind, args.model, args.budget, args.hours,
                                        args.grace, args.headroom, args.codex_version)
            if seconds is not None:
                print(seconds)
            return 0
        if args.action == "supervise":
            return supervise(json.loads(args.config))
        report = json.loads(Path(args.report).read_text())
        if report.get("budget_valid") is not True:
            raise AccountingError("budget result invalid or incomplete; inspect budget.json")
        return 0
    except (AccountingError, OSError, ValueError) as exc:
        print("[budget] " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
