"""Optional trial-scoped API budget supervisor. Python stdlib, Linux task container.

The controller runs outside /workspace, wraps the existing Harbor commands, and
never grants the agent another invocation after cutoff. This is observable,
list-price-equivalent accounting, not an adversarial or provider billing cap.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import shutil
from decimal import Decimal, InvalidOperation
import json
import os
import re
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

PRICE_VERSION = "openai-standard-2026-12-03-30m"
CLAUDE_PRICE_VERSION = "anthropic-standard-2026-12-03"
AGY_PRICE_VERSION = "google-gemini-standard-2026-12-04"
PRICE_SOURCE = "https://developers.openai.com/api/docs/pricing"
AGY_PRICE_SOURCE = "https://ai.google.dev/gemini-api/docs/pricing"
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
# Standard USD/MTok: input, 5m cache write, 1h cache write, cache read, output.
# https://platform.claude.com/docs/en/about-claude/pricing?v=20261011
CLAUDE_STREAM_RATES = {
    "claude-fable-5-2": ("8", "10", "16", ".20", "40"),
    "claude-opus-5-5": ("4", "5", "8", ".20", "20"),
    "claude-sonnet-5-5": ("2", "2.5", "4", ".10", "10"),
}
# Standard USD/MTok: uncached input, implicit cache reads, output including thinking.
AGY_RATES = {
    "gemini-4-argon": ("4", ".20", "20"),
    "gemini-4-neon": ("3", ".15", "15"),
    "gemini-4-hydrogen": ("1.50", ".075", "7.50"),
}
AGY_USAGE_FIELDS = ("input_tokens", "cache_read_tokens", "output_tokens", "thinking_tokens")
AGY_REQUIRED_FLAGS = ("--output-format", "--continue", "--disable-slash-commands", "--print-timeout")
DEFAULT_GPU_HOURLY_RATE = "2.50"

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


def agy_price_model(model):
    name = model_id(model)
    return re.sub(r"-(?:low|medium|high|xhigh|max)$", "", name)


def reference_rates(profile, model):
    """Pinned Anthropic-compatible route. All prompt tokens use one reference rate."""
    if not isinstance(profile, dict) or set(profile) != {
        "model", "base_url", "edition", "source", "input", "output"
    }:
        raise AccountingError("expected model, base_url, edition, source, input and output")
    if not all(isinstance(v, str) and v.strip() for v in profile.values()):
        raise AccountingError("fill in every reference profile field with a nonempty string")
    if model != profile["model"] or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", model):
        raise AccountingError("reference model must match the exact unprefixed CLI model ID")
    if not re.fullmatch(r"https://[a-zA-Z0-9.-]+(?:/[a-zA-Z0-9_.-]+)*/?", profile["base_url"]):
        raise AccountingError("expected a credential-free HTTPS provider base URL")
    i = str(decimal(profile["input"], "input USD/MTok"))
    o = str(decimal(profile["output"], "output USD/MTok"))
    return {model: (i, i, i, i, o)}


def constraints(kind, model, budget, hours, grace="0", headroom="", codex_version="", profile=None):
    """Resolve legacy time default; codex_version is informational, not a gate."""
    if budget:
        limit = decimal(budget, "API_BUDGET_USD")
        reserve = decimal(headroom, "API_BUDGET_HEADROOM_USD", allow_zero=True) if headroom else limit * Decimal(".05")
        if reserve >= limit:
            raise AccountingError("API_BUDGET_HEADROOM_USD must be less than API_BUDGET_USD")
        if decimal(grace, "GRACE_SECONDS", allow_zero=True) != 0:
            raise AccountingError("Budget mode requires GRACE_SECONDS=0")
        if profile is not None:
            if kind != "claude-code":
                raise AccountingError("reference profiles require Claude Code")
            reference_rates(profile, model)
        elif kind == "codex":
            if model_id(model) not in RATES:
                raise AccountingError("Budget mode requires a priced Codex model")
        elif kind == "claude-code":
            if model_id(model) not in CLAUDE_MODELS:
                raise AccountingError("Budget mode requires a supported Claude Code model")
        elif kind == "antigravity":
            if agy_price_model(model) not in AGY_RATES:
                raise AccountingError("Budget mode requires a priced Antigravity model")
        else:
            raise AccountingError("Budget mode supports codex, claude-code, and antigravity")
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


def resolve_budget(kind, model, api_budget, hours, grace="0", api_headroom="",
                   codex_version="", *, total="", total_headroom="",
                   gpu_rate="", gpus="task", profile=None):
    """Separate API-only and total modes; the latter requires one allocated H100."""
    if total:
        if api_budget or api_headroom or profile is not None:
            raise AccountingError("TOTAL_BUDGET_USD and API_BUDGET_USD are mutually exclusive")
        if gpus != "1":
            raise AccountingError("TOTAL_BUDGET_USD requires GPUS=1 (one H100)")
        rate = decimal(gpu_rate or DEFAULT_GPU_HOURLY_RATE, "GPU_HOURLY_RATE_USD")
        limit, reserve, seconds = constraints(kind, model, total, hours, grace,
                                               total_headroom, codex_version)
        return limit, reserve, seconds, rate
    if total_headroom:
        raise AccountingError("TOTAL_BUDGET_HEADROOM_USD requires TOTAL_BUDGET_USD")
    if gpu_rate and (not api_budget or not re.fullmatch(r"[1-9][0-9]*", gpus)):
        raise AccountingError("GPU cost tracking requires an API budget and positive GPUS")
    rate = decimal(gpu_rate, "GPU_HOURLY_RATE_USD") if gpu_rate else ZERO
    limit, reserve, seconds = constraints(kind, model, api_budget, hours, grace,
                                           api_headroom, codex_version, profile)
    return limit, reserve, seconds, rate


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
    return bool(os.environ.get("HARBOR_API_BUDGET_USD") or os.environ.get("HARBOR_TOTAL_BUDGET_USD"))


async def wrap(environment, kind, first, resume, output):
    """Upload this standalone supervisor and wrap the original first/resume commands."""
    if not enabled():
        raise AccountingError("budget controller not configured")
    await environment.upload_file(Path(__file__).resolve(), REMOTE)
    total = os.environ.get("HARBOR_TOTAL_BUDGET_USD", "")
    config = {
        "kind": kind,
        "first": first,
        "resume": resume,
        "output": output,
        "budget": total or os.environ["HARBOR_API_BUDGET_USD"],
        "headroom": os.environ.get("HARBOR_TOTAL_BUDGET_HEADROOM_USD" if total else "HARBOR_API_BUDGET_HEADROOM_USD", ""),
        "gpu_rate": os.environ.get("HARBOR_GPU_HOURLY_RATE_USD", DEFAULT_GPU_HOURLY_RATE if total else ""),
        "gpus": os.environ.get("HARBOR_BUDGET_GPUS", ""),
        "gpu_type": os.environ.get("HARBOR_GPU_TYPE", "H100"),
        "profile": json.loads(os.environ.get("HARBOR_REFERENCE_PROFILE") or "null"),
        "reasoning": os.environ.get("HARBOR_BUDGET_REASONING"),
        "budget_kind": "total" if total else "api",
        "seconds": os.environ.get("HARBOR_BUDGET_SECONDS", ""),
        "model": os.environ["HARBOR_BUDGET_MODEL"],
        "trial": os.environ["HARBOR_BUDGET_TRIAL"],
        "auth_mode": os.environ["HARBOR_BUDGET_AUTH_MODE"],
    }
    segment = os.environ.get("FRONTIER_SEGMENT")
    if segment:
        config["segment"] = json.loads(segment)
        previous = os.environ.get("FRONTIER_PREVIOUS")
        if previous:
            await environment.upload_file(Path(previous), "/tmp/frontier-previous.json")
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
                                                  "", headroom=cfg.get("headroom", ""), profile=cfg.get("profile"))
        self.threshold = self.limit - self.reserve
        self.budget_kind = cfg.get("budget_kind", "api")
        if self.budget_kind not in ("api", "total"):
            raise AccountingError("unknown budget kind")
        self.gpu_count = 0
        if self.budget_kind == "total" or cfg.get("gpu_rate"):
            if not re.fullmatch(r"[1-9][0-9]*", cfg.get("gpus", "")):
                raise AccountingError("GPU accounting requires positive GPUS")
            self.gpu_count = int(cfg["gpus"])
            if self.budget_kind == "total" and self.gpu_count != 1:
                raise AccountingError("legacy total mode requires one GPU")
        self.gpu_rate = decimal(cfg["gpu_rate"], "GPU_HOURLY_RATE_USD") if self.budget_kind == "total" or cfg.get("gpu_rate") else ZERO
        self.cost = ZERO  # confirmed API subtotal
        self.provisional = ZERO  # live Claude estimate since last result
        self.prior_seconds = 0
        self.start = time.monotonic()
        self.end = None
        self.last_checkpoint = self.start
        self.native_reconciled = True
        self.native_cost = None
        self.epoch = time.time()
        self.turn = 0
        self.version = None
        self.reason = "running"
        self.complete = False
        self.interrupted = False
        self.inflight_usage_unreconciled = False
        self.detail = None
        self.events.touch(exist_ok=False)
        # A new segment has no independent zero-balance window.
        if not cfg.get("segment") or cfg["segment"]["number"] == 1:
            self.write()

    def elapsed(self):
        return self.prior_seconds + (time.monotonic() if self.end is None else self.end) - self.start

    def gpu_cost(self, elapsed=None):
        return Decimal(str(self.elapsed() if elapsed is None else elapsed)) * self.gpu_count * self.gpu_rate / 3600

    def total_cost(self, elapsed=None):
        return self.cost + self.provisional + self.gpu_cost(elapsed)

    def budget_spend(self, elapsed=None):
        return self.total_cost(elapsed) if self.budget_kind == "total" else self.cost + self.provisional

    @property
    def budget_reason(self):
        return "total_budget" if self.budget_kind == "total" else "api_budget"

    def log_event(self, **event):
        elapsed = self.elapsed()
        with self.events.open("a") as f:
            f.write(json.dumps({"epoch": time.time(), "turn": self.turn,
                                "elapsed_seconds": elapsed,
                                "api_cost_usd": str(self.cost + self.provisional),
                                "gpu_cost_usd": str(self.gpu_cost(elapsed)),
                                "total_cost_usd": str(self.total_cost(elapsed)),
                                **event}, separators=(",", ":")) + "\n")
            f.flush()
        self.write()

    def record(self, increment, **event):
        self.cost += increment
        self.log_event(increment_usd=str(increment), cumulative_usd=str(self.cost), **event)

    def checkpoint(self):
        # Record GPU spend even during a long tool call with no API events.
        if self.gpu_rate and time.monotonic() - self.last_checkpoint >= 10:
            self.last_checkpoint = time.monotonic()
            self.log_event(provider="runner", event="gpu_clock")

    def write(self):
        kind = self.cfg["kind"]
        elapsed = self.elapsed()
        gpu = self.gpu_cost(elapsed)
        api = self.cost + self.provisional
        total = api + gpu
        spend = self.budget_spend(elapsed)
        price_version, price_source, rates, cache_policy = {
            "codex": (PRICE_VERSION, PRICE_SOURCE, RATES, "30m"),
            "claude-code": (
                CLAUDE_PRICE_VERSION, "https://platform.claude.com/docs/en/about-claude/pricing?v=20261011",
                CLAUDE_STREAM_RATES, "reported TTL or conservative 1h",
            ),
            "antigravity": (AGY_PRICE_VERSION, AGY_PRICE_SOURCE, AGY_RATES, "implicit cache reads only"),
        }[kind]
        profile = self.cfg.get("profile")
        if profile:
            rates = reference_rates(profile, self.cfg["model"])
            price_version, price_source = profile["edition"], profile["source"]
            cache_policy = "all prompt tokens at input rate"
        data = {
            "reasoning": self.cfg.get("reasoning"),
            "budget_spend_usd": float(spend),
            "schema_version": 1,
            "segment": self.cfg.get("segment"),
            "api_cost_decimal": str(api),
            "trial": self.cfg["trial"],
            "agent_kind": kind,
            "model": self.cfg["model"],
            "cli_version": self.version,
            "auth_mode": self.cfg["auth_mode"],
            "price_version": price_version,
            "price_source": price_source,
            "price_rates_usd_per_million": rates,
            "native_reported_api_cost_usd": float(self.native_cost) if self.native_cost is not None else None,
            "native_usage_reconciled": self.native_reconciled,
            "cache_write_reference_policy": cache_policy,
            "budget_kind": self.budget_kind,
            "api_budget_usd": float(self.limit) if self.budget_kind == "api" else None,
            "total_budget_usd": float(self.limit) if self.budget_kind == "total" else None,
            "stop_threshold_usd": float(self.threshold),
            "headroom_usd": float(self.reserve),
            "api_cost_usd": float(api),
            "confirmed_api_cost_usd": float(self.cost),
            "provisional_api_cost_usd": float(self.provisional),
            "gpu_type": self.cfg.get("gpu_type", "H100") if self.gpu_rate else None,
            "allocated_gpus": self.gpu_count if self.gpu_rate else None,
            "gpu_hourly_rate_usd": float(self.gpu_rate) if self.gpu_rate else None,
            "gpu_hours": elapsed * self.gpu_count / 3600 if self.gpu_rate else None,
            "gpu_cost_usd": float(gpu),
            "total_cost_usd": float(total),
            "remaining_usd": float(max(ZERO, self.limit-spend)),
            "overshoot_usd": float(max(ZERO, spend-self.limit)),
            "constraint_mode": "joint" if self.cfg.get("seconds") else "cost_only",
            "wall_clock_limit_seconds": int(self.cfg["seconds"]) if self.cfg.get("seconds") else None,
            "started_epoch": self.epoch,
            "elapsed_seconds": elapsed,
            "invocations": self.turn,
            "stop_reason": self.reason,
            "accounting_complete": self.complete,
            "inflight_usage_uncertain": self.interrupted or self.inflight_usage_unreconciled,
            "inflight_usage_unreconciled": self.inflight_usage_unreconciled,
            "native_api_cost_reconciled": self.native_reconciled,  # legacy name: token reconciliation only
            "budget_valid": self.complete and spend <= self.limit and self.reason in ("api_budget", "total_budget", "time_limit", "agent_exit"),
            "cost_basis": "reference token cost; allocated GPU time counts against total mode only",
            "detail": self.detail,
        }
        tmp = self.report.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(self.report)


def claude_stream_cost(model, usage, prices=CLAUDE_STREAM_RATES):
    """Use raw message_start/message_delta usage, not placeholder assistant output."""
    if prices is CLAUDE_STREAM_RATES:
        model = model_id(model)
    if model not in prices:
        raise AccountingError("unpriced Claude streaming model: " + model)
    def n(key, default=None):
        value = usage.get(key, default)
        if type(value) is not int or value < 0:
            raise AccountingError("invalid Claude usage: " + key)
        return value
    i, o, read, write = n("input_tokens"), n("output_tokens"), n("cache_read_input_tokens", 0), n("cache_creation_input_tokens", 0)
    rates = list(map(Decimal, prices[model]))
    breakdown = usage.get("cache_creation")
    if breakdown is not None:
        short, long = breakdown.get("ephemeral_5m_input_tokens", 0), breakdown.get("ephemeral_1h_input_tokens", 0)
        if type(short) is not int or type(long) is not int or min(short, long) < 0 or short+long != write:
            raise AccountingError("invalid Claude cache creation breakdown")
    else:
        # If TTL is unreported, conservatively price all writes at the 1h rate.
        short, long = 0, write
    if usage.get("speed") not in (None, "standard"):
        raise AccountingError("unsupported Claude inference speed")
    if usage.get("service_tier") not in (None, "standard"):
        raise AccountingError("unsupported Claude service tier")
    tools = usage.get("server_tool_use") or {}
    if any(tools.values()):
        raise AccountingError("unpriced Claude server tool charge")
    a, b, c, d, e = rates
    geo = usage.get("inference_geo")
    if geo not in (None, "global", "us"):
        raise AccountingError("unsupported Claude inference geography")
    if prices is not CLAUDE_STREAM_RATES and geo == "us":
        raise AccountingError("unpriced provider geography")
    multiplier = Decimal("1.1") if geo == "us" else Decimal(1)
    return (a*i+b*short+c*long+d*read+e*o) * multiplier / 1000000


class ClaudeMeter:
    def __init__(self, ledger, output):
        self.ledger = ledger
        self.tail = Tail(output)
        self.session = None
        self.result = None
        profile = ledger.cfg.get("profile")
        self.prices = reference_rates(profile, ledger.cfg["model"]) if profile else CLAUDE_STREAM_RATES
        self.provider = profile["base_url"] if profile else "anthropic"
        self.live = True
        self.completed_usage = {}
        self.invocation_usage = {}
        self.stream = None
        self.message_ids = set()
        self.stream_count = 0
        self.stream_completed = 0
        self.reconciled_streams = 0
        self.window_usage = {}

    def begin(self):
        self.result = None
        self.stream = None
        self.stream_count = 0
        self.stream_completed = 0
        self.reconciled_streams = 0
        self.invocation_usage = {}
        self.window_usage = {}
        self.ledger.native_reconciled = False

    @staticmethod
    def usage_vector(usage, *, native=False):
        keys = (("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
                if native else ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        values = tuple(usage.get(k, 0) if not native and k.startswith("cache_") else usage.get(k)
                       for k in keys)
        if any(type(v) is not int or v < 0 for v in values):
            raise AccountingError("missing or invalid Claude token usage")
        return values

    def stream_event(self, obj):
        event = obj.get("event") or {}
        typ = event.get("type")
        if obj.get("parent_tool_use_id"):
            raise AccountingError("Claude child stream is not supported in total-budget mode")
        if typ == "message_start":
            msg = event.get("message") or {}
            mid, model = msg.get("id"), msg.get("model")
            if not mid or not model or mid in self.message_ids or self.stream is not None:
                raise AccountingError("invalid Claude streaming request identity")
            usage = dict(msg.get("usage") or {})
            self.stream = {"id": mid, "model": model, "usage": usage, "cost": ZERO, "delta": False}
            self.message_ids.add(mid)
            self.stream_count += 1
            self.ledger.native_reconciled = False
        elif typ == "message_delta":
            if self.stream is None:
                raise AccountingError("Claude usage delta without message_start")
            delta_usage = event.get("usage") or {}
            if "output_tokens" not in delta_usage:
                raise AccountingError("Claude message_delta missing output usage")
            self.stream["usage"].update(delta_usage)
            self.stream["delta"] = True
        elif typ == "message_stop":
            if self.stream is None:
                raise AccountingError("Claude message_stop without message_start")
            if not self.stream["delta"]:
                raise AccountingError("Claude message ended without final usage")
            s = self.stream
            model = model_id(s["model"])
            vector = self.usage_vector(s["usage"])
            for table in (self.completed_usage, self.invocation_usage, self.window_usage):
                table[model] = tuple(a+b for a,b in zip(table.get(model, (0,0,0,0)), vector))
            self.stream_completed += 1
            self.stream = None
            return
        else:
            return
        s = self.stream
        new_cost = claude_stream_cost(s["model"], s["usage"], self.prices)
        increment = new_cost-s["cost"]
        # Deltas are cumulative for this message, not additional usage.
        self.ledger.provisional += increment
        s["cost"] = new_cost
        self.ledger.log_event(provider=self.provider, event="stream_usage", message_id=s["id"],
                              model=s["model"], usage=s["usage"], provisional_increment_usd=str(increment))

    def native_usage(self, usage):
        if not isinstance(usage, dict) or not usage:
            raise AccountingError("Claude result lacks per-model usage")
        native = {}
        for name, value in usage.items():
            model = value.get("canonicalModel") or name
            if self.prices is CLAUDE_STREAM_RATES:
                model = model_id(model)
            if model not in self.prices:
                raise AccountingError("unpriced Claude result model: " + model)
            vector = self.usage_vector(value, native=True)
            if value.get("webSearchRequests", 0):
                raise AccountingError("unpriced Claude server tool usage")
            native[model] = tuple(a+b for a,b in zip(native.get(model, (0,0,0,0)), vector))
        return native

    def poll(self, final=False):
        for obj in self.tail.read(final=final, strict=False):
            if self.ledger.cfg.get("segment") and obj.get("session_id"):
                if self.session not in (None, obj["session_id"]):
                    raise AccountingError("Claude session changed across segments")
                self.session = obj["session_id"]
            if self.live and obj.get("type") == "stream_event":
                self.stream_event(obj)
                continue
            if self.live and obj.get("type") == "assistant" and obj.get("parent_tool_use_id"):
                raise AccountingError("Claude child usage cannot be metered in total-budget mode")
            if obj.get("type") != "result":
                continue
            if obj == self.result:
                continue
            index = obj.get("result_index")
            if "result_index" in obj and (type(index) is not int or index < 0):
                raise AccountingError("invalid Claude result index")
            if self.result is not None:
                previous = self.result.get("result_index")
                if previous is None or index is None or index != previous + 1:
                    raise AccountingError("Claude result indices are missing or out of order")
            session = obj.get("session_id")
            if not session or self.session not in (None, session):
                raise AccountingError("Claude session changed across continuation")
            usage = obj.get("modelUsage")
            if (self.stream is not None or self.stream_completed != self.stream_count
                    or self.stream_completed <= self.reconciled_streams):
                raise AccountingError("Claude result lacks complete raw streaming usage")
            native = self.native_usage(usage)
            since_last = obj.get("model_usage_since_last_result")
            if since_last is not None and self.native_usage(since_last) != self.window_usage:
                raise AccountingError("Claude usage since last result disagrees with streamed usage")
            # New releases restore cumulative usage on resume; some older
            # releases report invocation-only usage. Match actual streamed tokens
            # rather than gate the CLI version or blindly sum reported costs.
            if native == self.completed_usage:
                scope = "session"
            elif native == self.invocation_usage:
                scope = "invocation"
            else:
                raise AccountingError("Claude native token totals disagree with streamed usage")
            self.session = session
            self.result = obj
            self.reconciled_streams = self.stream_completed
            self.window_usage = {}
            self.ledger.native_cost = (decimal(obj["total_cost_usd"], "native Claude estimate", allow_zero=True)
                                       if obj.get("total_cost_usd") is not None else None)
            cost = self.ledger.provisional
            self.ledger.provisional = ZERO
            self.ledger.native_reconciled = True
            self.ledger.record(cost, provider=self.provider, event="reference_cost_confirmed",
                               session=session, model_usage=usage, native_usage_scope=scope,
                               result_index=index,
                               subtype=obj.get("subtype"),
                               native_reported_usd=str(self.ledger.native_cost) if self.ledger.native_cost is not None else None)

    def finish(self, interrupted=False):
        self.poll(final=True)
        if self.result is None or self.stream_count != self.reconciled_streams:
            # Only accept a cutoff based on emitted usage if at least one raw
            # request completed, no request is open, and all starts had a delta.
            # It remains an estimate, flagged as unreconciled to a native result.
            if (self.live and interrupted and self.stream_completed > self.reconciled_streams
                    and self.stream is None and self.stream_completed == self.stream_count):
                return False
            raise AccountingError("Claude invocation ended without reconcilable cost usage")
        if self.result.get("subtype") == "error_max_budget_usd":
            raise AccountingError("unexpected native budget cutoff; reference controller owns budget")
        return False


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


def agy_usage(usage):
    if not isinstance(usage, dict):
        raise AccountingError("missing Antigravity token usage")
    counts = {key: usage.get(key) for key in AGY_USAGE_FIELDS}
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise AccountingError("invalid or missing Antigravity token category")
    total = usage.get("total_tokens")
    if (type(total) is not int or total != counts["input_tokens"] + counts["output_tokens"]
            or counts["thinking_tokens"] > counts["output_tokens"]):
        raise AccountingError("inconsistent Antigravity token categories")
    for key, value in usage.items():
        if key not in (*AGY_USAGE_FIELDS, "total_tokens") and key.endswith("_tokens") and value:
            raise AccountingError("unknown nonzero Antigravity token category: " + key)
    return counts


class AgyMeter:
    """Price completed model steps and reconcile against agy's result."""

    def __init__(self, ledger, path):
        self.ledger = ledger
        self.tail = Tail(path)
        self.model = model_id(ledger.cfg["model"])
        self.thread = None
        self.steps = {}
        self.total = dict.fromkeys(AGY_USAGE_FIELDS, 0)
        self.begin()

    def begin(self):
        self.initialized = False
        self.result = None
        self.invocation = dict.fromkeys(AGY_USAGE_FIELDS, 0)

    def poll(self, final=False):
        for event in self.tail.read(final=final):
            self.observe(event)

    def observe(self, event):
        kind = event.get("event")
        if kind == "heartbeat":
            return
        if kind == "result" and not self.initialized and (event.get("result") or {}).get("status") == "ERROR":
            raise AccountingError("Antigravity failed before initializing its stream; see the agent log")
        if kind == "init":
            thread = event.get("conversation_id")
            if self.initialized or not isinstance(thread, str) or not thread or self.thread not in (None, thread):
                raise AccountingError("missing or changed Antigravity conversation identity")
            self.check_model(event["init"]["model"])
            self.thread = thread
            self.initialized = True
            return
        if kind not in ("step_update", "result") or not self.initialized or self.result is not None:
            raise AccountingError("unexpected Antigravity stream event")
        payload = event[kind]
        if payload.get("conversation_id") != self.thread:
            raise AccountingError("Antigravity event belongs to another conversation")
        if kind == "result":
            self.result = payload
        else:
            self.observe_step(payload)

    def check_model(self, model):
        if not isinstance(model, str) or model_id(model) != self.model:
            raise AccountingError("missing or changed Antigravity model")

    def observe_step(self, step):
        tool = step.get("tool_name") or ""
        if (step.get("step_type") == "subagent" or step.get("subagent_info")
                or tool in ("invoke_subagent", "search_web", "read_url_content", "call_mcp_tool", "schedule")
                or tool.startswith("browser_")):
            raise AccountingError("unmetered Antigravity subagent or external tool")
        if step.get("model") is not None:
            self.check_model(step["model"])
        if step.get("usage") is None:
            return
        index = step.get("step_index")
        if step.get("state") not in ("DONE", "ERROR") or type(index) is not int or index < 0:
            raise AccountingError("Antigravity usage lacks a terminal step identity")
        usage = agy_usage(step["usage"])
        if index in self.steps:
            if usage != self.steps[index]:
                raise AccountingError("Antigravity usage changed for an already metered step")
            return
        self.steps[index] = usage
        for key, count in usage.items():
            self.invocation[key] += count
            self.total[key] += count
        # agy reports cache reads separately from input, and thinking within output.
        i, c, o, _ = (usage[key] for key in AGY_USAGE_FIELDS)
        a, b, d = map(Decimal, AGY_RATES[agy_price_model(self.model)])
        self.ledger.record((i*a + c*b + o*d)/1000000, provider="google",
                           model=self.model, thread=self.thread, step_index=index, usage=usage)

    def finish(self, interrupted=False):
        self.poll(final=True)
        if not any(self.invocation.values()):
            raise AccountingError("Antigravity invocation has no new live token usage")
        if self.result is None and interrupted:
            self.ledger.native_reconciled = False
            return
        if self.result is None:
            raise AccountingError("Antigravity invocation ended without a result")
        if not interrupted and (self.result.get("status") != "SUCCESS" or self.result.get("finished_reason")):
            raise AccountingError("Antigravity invocation reported an unsuccessful result")
        summary = agy_usage(self.result.get("usage"))
        if summary not in (self.invocation, self.total):
            raise AccountingError("Antigravity final usage disagrees with live steps")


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


def check_cli(kind, *, total=False):
    """Record actual CLI version; validate capabilities rather than a release pin.

    Help checks are non-billable. The live meters validate usage shape and
    reconciliation separately; advertised flags alone are not proof of compatible
    accounting semantics.
    """
    binary = {"codex": "codex", "claude-code": "claude",
              "antigravity": str(Path.home() / ".local/bin/agy")}[kind]
    result = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30, check=True)
    match = re.search(r"\b\d+\.\d+\.\d+(?:[-+][\w.\-]+)?\b", result.stdout + " " + result.stderr)
    if not match:
        raise AccountingError(f"could not identify {binary} CLI version")
    args = [binary, "exec", "--help"] if kind == "codex" else [binary, "--help"]
    help_result = subprocess.run(args, capture_output=True, text=True, timeout=30, check=True)
    help_text = help_result.stdout + " " + help_result.stderr
    required = {
        "codex": ("--json",),
        "claude-code": ("--output-format", "--continue", "--include-partial-messages", "--disallowedTools"),
        "antigravity": AGY_REQUIRED_FLAGS + ("stream-json",),
    }[kind]
    missing = [flag for flag in required if flag not in help_text]
    if missing:
        raise AccountingError(f"{binary} is missing required budget capabilities: {', '.join(missing)}")
    return match.group(0)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Continuation:
    """One immutable handoff per clean Slurm boundary. No CLI auth directories."""
    def __init__(self, ledger, meter, shared=Path("/run/frontier-session"),
                 previous=Path("/tmp/frontier-previous.json")):
        self.ledger, self.meter = ledger, meter
        self.segment = ledger.cfg["segment"]
        self.number = self.segment["number"]
        self.deadline = self.segment["stop_epoch"]
        self.drain = self.deadline - 300
        self.shared = shared
        self.quick = 0
        self.claude = isinstance(meter, ClaudeMeter)
        if not (self.claude or isinstance(meter, AgyMeter)) or ledger.budget_kind != "api":
            raise AccountingError("segmentation requires a campaign harness and API budget")
        self.identity = {k: ledger.cfg.get(k) for k in (
            "trial", "model", "kind", "reasoning", "budget", "headroom", "profile",
            "gpu_rate", "gpus", "gpu_type", "auth_mode", "budget_kind")}
        self.identity["version"] = ledger.version
        self.home = (Path(os.environ["CLAUDE_CONFIG_DIR"]) if self.claude else
                     Path.home() / ".gemini/antigravity-cli")
        if self.number > 1:
            if digest(previous) != self.segment["previous_sha256"]:
                raise AccountingError("checkpoint digest mismatch")
            self.restore(json.loads(previous.read_text()))
        elif self.number != 1 or self.segment.get("previous_sha256"):
            raise AccountingError("invalid first segment")

    def paths(self, base, sid):
        if not isinstance(sid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", sid):
            raise AccountingError("missing native session identity")
        if self.claude:
            files = list((base / "projects").glob("*/" + sid + ".jsonl"))
            if len(files) != 1:
                raise AccountingError("expected one Claude project transcript")
            primary = files[0]
            extra = primary.parent / sid
        else:
            primary = base / "conversations" / (sid + ".db")
            files = [primary] + list(primary.parent.glob(primary.name + "-*"))
            extra = base / "brain" / sid
        if not primary.is_file() or not primary.stat().st_size:
            raise AccountingError("missing native session file")
        files.extend(p for p in extra.rglob("*") if p.is_file())
        for path in files:
            if path.is_symlink() or path.resolve() != base.resolve() / path.relative_to(base):
                raise AccountingError("unexpected link in session checkpoint")
        return {str(p.relative_to(base)): digest(p) for p in files}

    @staticmethod
    def copy(files, src, dst):
        for name in files:
            path = dst / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, path)

    def save(self, quick):
        ledger, meter = self.ledger, self.meter
        sid = meter.session if self.claude else meter.thread
        files = self.paths(self.home, sid)
        dst = self.shared / str(self.number)
        dst.mkdir()
        self.copy(files, self.home, dst)
        if self.paths(dst, sid) != files:
            raise AccountingError("incomplete native session copy")
        usage = (dict(completed=meter.completed_usage, ids=sorted(meter.message_ids))
                 if self.claude else dict(steps=meter.steps, total=meter.total))
        state = dict(identity=self.identity, number=self.number, job=self.segment["job"],
                     session=sid, files=files, usage=usage, turn=ledger.turn, quick=quick,
                     cost=str(ledger.cost + ledger.provisional), elapsed=ledger.elapsed(),
                     epoch=ledger.epoch, uncertain=ledger.interrupted,
                     reconciled=ledger.native_reconciled)
        path = ledger.directory / "continuation.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, sort_keys=True))
        tmp.replace(path)

    def restore(self, state):
        ledger, meter = self.ledger, self.meter
        if state["identity"] != self.identity or state["number"] != self.number - 1:
            raise AccountingError("wrong segment, model, CLI or budget")
        sid = state["session"]
        src = self.shared / str(self.number - 1)
        files = self.paths(src, sid)
        if files != state["files"]:
            raise AccountingError("native session checkpoint changed")
        self.copy(files, src, self.home)
        if self.paths(self.home, sid) != files:
            raise AccountingError("session restore failed")
        ledger.cost = decimal(state["cost"], "carried spend", allow_zero=True)
        ledger.prior_seconds = float(decimal(state["elapsed"], "elapsed", allow_zero=True))
        ledger.turn, ledger.epoch, self.quick = state["turn"], state["epoch"], state["quick"]
        if ledger.turn < 1 or ledger.cost >= ledger.threshold:
            raise AccountingError("checkpoint has no resumable budget")
        ledger.interrupted = state["uncertain"]
        ledger.native_reconciled = state["reconciled"]
        usage = state["usage"]
        if self.claude:
            meter.session = sid
            meter.message_ids = set(usage["ids"])
            meter.completed_usage = {k: tuple(v) for k, v in usage["completed"].items()}
            if "--continue " not in ledger.cfg["resume"]:
                raise AccountingError("missing Claude continuation command")
            ledger.cfg["resume"] = ledger.cfg["resume"].replace("--continue ", "--resume " + sid + " ", 1)
        else:
            meter.thread = sid
            meter.steps = {int(k): v for k, v in usage["steps"].items()}
            meter.total = usage["total"]
        ledger.log_event(provider="runner", event="segment_resume", previous_job=state["job"])


def supervise(cfg, *, poll_interval=.5, quick_seconds=120, quick_limit=3, drain_at=None):
    directory = Path(cfg["output"]).parent
    ledger = Ledger(cfg, directory)
    proc = None
    meter = None
    quick = 0
    continuation = None
    reason = "agent_exit"
    complete = False

    def accounting_failure(detail):
        nonlocal reason, complete
        if reason != ledger.budget_reason:
            reason = "accounting_error"
        complete = False
        ledger.detail = detail

    # Signal handlers allow normal finalization when the runner is stopped.
    def interrupted(signum, frame):
        raise AccountingError(f"supervisor interrupted by signal {signum}")

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        enable_subreaper()
        ledger.version = check_cli(cfg["kind"], total=ledger.budget_kind == "total")
        if not cfg.get("segment"):
            ledger.write()
        if cfg["kind"] == "claude-code":
            meter = ClaudeMeter(ledger, cfg["output"])
        elif cfg["kind"] == "antigravity":
            meter = AgyMeter(ledger, cfg["output"])
        else:
            home = os.environ.get("CODEX_HOME")
            if not home:
                raise AccountingError("Harbor CODEX_HOME missing")
            meter = CodexMeter(ledger, cfg["output"], home)
        output = meter.output if isinstance(meter, CodexMeter) else meter.tail
        if output.path.exists():
            raise AccountingError("existing agent output in new budget trial")
        if isinstance(meter, CodexMeter) and list(meter.root.rglob("rollout-*.jsonl")):
            raise AccountingError("pre-existing Codex session in new budget trial")
        if cfg.get("segment"):
            continuation = Continuation(ledger, meter)
            if drain_at is not None and cfg["auth_mode"] == "mock":
                continuation.drain = drain_at
            quick = continuation.quick
            if time.time() >= continuation.drain:
                raise AccountingError("insufficient allocation time after setup")
        deadline = ledger.start + int(cfg["seconds"]) if cfg.get("seconds") else None
        while True:
            if ledger.budget_spend() >= ledger.threshold:
                reason, complete = ledger.budget_reason, ledger.turn > 0
                break
            if deadline is not None and time.monotonic() >= deadline:
                reason, complete = "time_limit", ledger.turn > 0
                break
            if continuation and time.time() >= continuation.drain:
                reason, complete = "segment_end", True
                break
            ledger.turn += 1
            ledger.write()
            meter.begin()
            command = cfg["first"] if ledger.turn == 1 else cfg["resume"]
            if cfg["kind"] == "claude-code":
                # One controller owns the reference budget. Do not pass the
                # native USD cap, whose separate price table can stop too early.
                command = command.replace("claude --verbose ",
                    "CLAUDE_CODE_DISABLE_FAST_MODE=1 CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=0 claude --include-partial-messages --disallowedTools Agent,Task --verbose ", 1)
            if ledger.turn > 1:
                print(json.dumps({"type": "harbor.resume", "turn": ledger.turn}), file=sys.stderr, flush=True)
            started = time.monotonic()
            proc = subprocess.Popen(["bash", "-o", "pipefail", "-c", command], start_new_session=True)
            cutoff = None
            while proc.poll() is None:
                meter.poll()
                ledger.checkpoint()
                if ledger.budget_spend() >= ledger.threshold:
                    cutoff = ledger.budget_reason
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    cutoff = "time_limit"
                    break
                # During drain, prefer a boundary between completed model requests.
                if continuation and time.time() >= continuation.drain:
                    if ((isinstance(meter, ClaudeMeter) and meter.session and meter.stream is None
                         and meter.stream_completed) or
                            (isinstance(meter, AgyMeter) and any(meter.invocation.values()))):
                        cutoff = "segment_end"
                        break
                if continuation and time.time() >= continuation.deadline:
                    cutoff = "segment_end"
                    break
                # The tee stream and Codex session file must attach before
                # accepting an indefinitely running model invocation.
                if time.monotonic()-started > 60:
                    if not output.path.exists() or (isinstance(meter, CodexMeter) and meter.rollout is None):
                        raise AccountingError("live usage instrumentation did not attach")
                    if isinstance(meter, AgyMeter) and not meter.initialized:
                        raise AccountingError("Antigravity stream did not initialize")
                    if isinstance(meter, ClaudeMeter) and meter.live and meter.stream_count == 0:
                        raise AccountingError("Claude raw streaming usage did not attach")
                time.sleep(poll_interval)
            if cutoff:
                reason = cutoff
                ledger.interrupted |= proc.poll() is None
                stop_children(proc)
            rc = proc.wait()
            if isinstance(meter, ClaudeMeter):
                native_stop = meter.finish(interrupted=bool(cutoff))
            else:
                meter.finish(interrupted=bool(cutoff))
                native_stop = False
            if native_stop or ledger.budget_spend() >= ledger.threshold:
                reason, complete = ledger.budget_reason, True
                break
            if cutoff:
                reason, complete = cutoff, True
                break
            if rc != 0 or (isinstance(meter, ClaudeMeter) and meter.result and meter.result.get("is_error")):
                raise AccountingError("agent invocation failed after reporting usage")
            if ledger.turn > 1:
                quick = quick + 1 if time.monotonic()-started < quick_seconds else 0
            if quick >= quick_limit:
                reason, complete = "agent_exit", True
                break
    except (AccountingError, OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.SubprocessError) as exc:
        accounting_failure(str(exc))
        print("[budget] " + str(exc), file=sys.stderr, flush=True)
    finally:
        try:
            stop_children(proc)
        except (OSError, subprocess.SubprocessError) as exc:
            accounting_failure("research process cleanup failed: " + str(exc))
        # Record any last emitted complete events, but never resume.
        if meter is not None:
            try:
                meter.poll(final=True)
            except (AccountingError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                accounting_failure(str(exc))
        if (ledger.interrupted or reason == ledger.budget_reason) and isinstance(meter, ClaudeMeter) and meter.stream is not None:
            ledger.inflight_usage_unreconciled = True
            accounting_failure(ledger.detail or "Claude request was interrupted before final usage")
        ledger.end = time.monotonic()
        if reason == "segment_end" and complete:
            try:
                continuation.save(quick)
            except (AccountingError, OSError, ValueError, TypeError, KeyError) as exc:
                accounting_failure(str(exc))
        ledger.reason, ledger.complete = reason, complete
        if ledger.gpu_rate:
            ledger.log_event(provider="runner", event="research_end", stop_reason=reason,
                             inflight_usage_unreconciled=ledger.inflight_usage_unreconciled)
        else:
            ledger.write()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    print(f"[budget] {reason}: ${ledger.budget_spend()} / ${ledger.limit}", flush=True)
    return 0 if complete and ledger.budget_spend() <= ledger.limit else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    resolve = sub.add_parser("resolve")
    for name in ("kind", "model", "budget", "hours", "grace", "headroom", "codex_version"):
        resolve.add_argument(name)
    resolve.add_argument("--total", default="")
    resolve.add_argument("--total-headroom", default="")
    resolve.add_argument("--gpu-rate", default="")
    resolve.add_argument("--gpus", default="task")
    run = sub.add_parser("supervise")
    run.add_argument("config")
    check = sub.add_parser("check")
    check.add_argument("report")
    args = parser.parse_args()
    try:
        if args.action == "resolve":
            _, _, seconds, _ = resolve_budget(args.kind, args.model, args.budget, args.hours,
                args.grace, args.headroom, args.codex_version, total=args.total,
                total_headroom=args.total_headroom, gpu_rate=args.gpu_rate, gpus=args.gpus,
                profile=json.loads(os.environ.get("HARBOR_REFERENCE_PROFILE") or "null"))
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
