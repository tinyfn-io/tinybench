"""Unified benchmark harness: LLMs with vs. without TinyFn MCP tools.

Runs every task in tasks.py against one or more OpenRouter models under two
conditions:

  baseline  — the model answers from its own reasoning, no tools
  tinyfn    — the model gets the TinyFn MCP category server for the task
              (e.g. https://api.tinyfn.io/mcp/hash/) as a toolset

Usage:
    uv run harness.py                          # default models, all tasks
    uv run harness.py --models openai/gpt-4o-mini
    uv run harness.py --tasks md5 sha256 --conditions tinyfn
    uv run harness.py --list

Results land in results/run-<timestamp>.json and results/summary-<timestamp>.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.usage import UsageLimits

from tasks import TASKS, Task

load_dotenv(Path(__file__).parent / ".env")

RESULTS_DIR = Path(__file__).parent / "results"

DEFAULT_MODELS = [
    "openai/gpt-5.4-mini",
    "google/gemini-3.7-flash",
    "anthropic/claude-haiku-4.5",
    "anthropic/claude-sonnet-5",
]

BASELINE_SYSTEM_PROMPT = (
    "You are a careful assistant. Answer the question as precisely as you "
    "can using only your own reasoning. Always give a definite final answer "
    "in the requested format, even if you are unsure."
)

TINYFN_SYSTEM_PROMPT = (
    "You are a careful assistant with access to TinyFn utility tools. "
    "Use the tools to compute exact results instead of estimating. "
    "Always give a definite final answer in the requested format."
)

ANSWER_RE = re.compile(r"ANSWER:\s*(.+?)\s*$", re.MULTILINE)


@dataclass
class RunResult:
    model: str
    condition: str
    task_id: str
    category: str
    expected: str
    answer: str | None
    raw_output: str | None
    correct: bool
    tool_calls: int
    error: str | None
    duration_s: float


def extract_answer(output: str) -> str | None:
    matches = ANSWER_RE.findall(output)
    return matches[-1] if matches else None


def count_tool_calls(messages) -> int:
    return sum(
        1
        for m in messages
        if isinstance(m, ModelResponse)
        for part in m.parts
        if isinstance(part, ToolCallPart)
    )


def build_agent(model_name: str, condition: str, task: Task,
                mcp_base: str, tinyfn_key: str) -> Agent:
    model = OpenAIChatModel(
        model_name,
        provider=OpenRouterProvider(api_key=os.environ["OPENROUTER_API_KEY"]),
    )
    if condition == "baseline":
        return Agent(model, system_prompt=BASELINE_SYSTEM_PROMPT)
    server = MCPToolset(
        f"{mcp_base}/{task.category}/",
        headers={"X-API-Key": tinyfn_key},
        init_timeout=30,
    )
    return Agent(model, system_prompt=TINYFN_SYSTEM_PROMPT, toolsets=[server])


async def run_one(model_name: str, condition: str, task: Task,
                  mcp_base: str, tinyfn_key: str,
                  sem: asyncio.Semaphore, console: Console) -> RunResult:
    async with sem:
        start = time.monotonic()
        answer = raw = error = None
        correct = False
        tool_calls = 0
        for attempt in (1, 2):
            try:
                agent = build_agent(model_name, condition, task, mcp_base, tinyfn_key)
                async with agent:
                    result = await agent.run(
                        task.prompt,
                        usage_limits=UsageLimits(request_limit=8),
                    )
                raw = result.output
                tool_calls = count_tool_calls(result.all_messages())
                answer = extract_answer(raw)
                correct = answer is not None and task.check(answer)
                error = None
                break
            except Exception as e:  # noqa: BLE001 — record and move on
                error = f"{type(e).__name__}: {e}"
                if attempt == 1:
                    await asyncio.sleep(2)
        duration = time.monotonic() - start
        mark = "[green]PASS[/green]" if correct else "[red]FAIL[/red]"
        note = f" ({error.splitlines()[0][:80]})" if error else ""
        console.print(
            f"{mark} {model_name} / {condition:8s} / {task.id:22s}"
            f" tools={tool_calls}{note}"
        )
        return RunResult(
            model=model_name, condition=condition, task_id=task.id,
            category=task.category, expected=task.expected, answer=answer,
            raw_output=raw, correct=correct, tool_calls=tool_calls,
            error=error, duration_s=round(duration, 2),
        )


def infra_error_report(results: list[RunResult]) -> str | None:
    """Describe infrastructure failures that would corrupt the scores.

    A run that exhausts its OpenRouter credits mid-flight returns HTTP 402 for
    every later call, which scores identically to a model getting everything
    wrong. Those runs must never be published as results.
    """
    errored = [r for r in results if r.error]
    if not errored:
        return None
    lines = [f"{len(errored)} of {len(results)} evaluations failed with errors "
             "— these are NOT model failures and must not be scored:"]
    by_kind: dict[str, int] = defaultdict(int)
    for r in errored:
        kind = "payment/credits (HTTP 402)" if "402" in r.error else r.error.split(":")[0]
        by_kind[kind] += 1
    for kind, n in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {n:4d}x {kind}")
    return "\n".join(lines)


def summarize(results: list[RunResult]) -> str:
    """Build a markdown summary: per model×condition accuracy + task matrix."""
    lines = ["# TinyFn benchmark results", ""]
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    lines.append(f"Tasks: {len({r.task_id for r in results})}  ·  "
                 f"Models: {len({r.model for r in results})}")
    lines.append("")

    by_mc: dict[tuple[str, str], list[RunResult]] = defaultdict(list)
    for r in results:
        by_mc[(r.model, r.condition)].append(r)

    lines.append("## Accuracy")
    lines.append("")
    lines.append("| Model | Condition | Correct | Accuracy |")
    lines.append("|---|---|---|---|")
    for (model, condition), rs in sorted(by_mc.items()):
        n_ok = sum(r.correct for r in rs)
        lines.append(f"| {model} | {condition} | {n_ok}/{len(rs)} "
                     f"| {n_ok / len(rs):.0%} |")
    lines.append("")

    models = sorted({r.model for r in results})
    conditions = sorted({r.condition for r in results})
    lookup = {(r.model, r.condition, r.task_id): r for r in results}
    task_ids = [t.id for t in TASKS if any(r.task_id == t.id for r in results)]
    task_cat = {t.id: t.category for t in TASKS}

    lines.append("## Per-task results")
    lines.append("")
    header = "| Task | Category | " + " | ".join(
        f"{m}<br>({c})" for m in models for c in conditions) + " |"
    lines.append(header)
    lines.append("|---" * (2 + len(models) * len(conditions)) + "|")
    for tid in task_ids:
        cells = []
        for m in models:
            for c in conditions:
                r = lookup.get((m, c, tid))
                cells.append("—" if r is None else ("✅" if r.correct else "❌"))
        lines.append(f"| {tid} | {task_cat[tid]} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def print_summary(results: list[RunResult], console: Console) -> None:
    by_mc: dict[tuple[str, str], list[RunResult]] = defaultdict(list)
    for r in results:
        by_mc[(r.model, r.condition)].append(r)
    table = Table(title="TinyFn benchmark — accuracy")
    table.add_column("Model")
    table.add_column("Condition")
    table.add_column("Correct", justify="right")
    table.add_column("Accuracy", justify="right")
    for (model, condition), rs in sorted(by_mc.items()):
        n_ok = sum(r.correct for r in rs)
        table.add_row(model, condition, f"{n_ok}/{len(rs)}", f"{n_ok/len(rs):.0%}")
    console.print(table)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help="OpenRouter model slugs")
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="Task ids to run (default: all)")
    parser.add_argument("--conditions", nargs="+",
                        default=["baseline", "tinyfn"],
                        choices=["baseline", "tinyfn"])
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--list", action="store_true", help="List tasks and exit")
    args = parser.parse_args()

    console = Console()

    if args.list:
        for t in TASKS:
            console.print(f"{t.id:22s} [{t.category:9s}] expected: {t.expected}")
        return

    tasks = TASKS
    if args.tasks:
        unknown = set(args.tasks) - {t.id for t in TASKS}
        if unknown:
            raise SystemExit(f"Unknown task ids: {', '.join(sorted(unknown))}")
        tasks = [t for t in TASKS if t.id in set(args.tasks)]

    mcp_base = os.environ.get("TINYFN_MCP_BASE", "https://api.tinyfn.io/mcp").rstrip("/")
    tinyfn_key = os.environ.get("TINYFN_API_KEY", "")
    if "tinyfn" in args.conditions and not tinyfn_key:
        raise SystemExit("TINYFN_API_KEY is required for the tinyfn condition")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is required")

    sem = asyncio.Semaphore(args.concurrency)
    jobs = [
        run_one(model, condition, task, mcp_base, tinyfn_key, sem, console)
        for model in args.models
        for condition in args.conditions
        for task in tasks
    ]
    console.print(f"Running {len(jobs)} evaluations "
                  f"({len(tasks)} tasks × {len(args.conditions)} conditions × "
                  f"{len(args.models)} models)…\n")
    results = list(await asyncio.gather(*jobs))

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = RESULTS_DIR / f"run-{stamp}.json"
    json_path.write_text(json.dumps([asdict(r) for r in results], indent=2,
                                    ensure_ascii=False))
    md_path = RESULTS_DIR / f"summary-{stamp}.md"
    md_path.write_text(summarize(results))

    console.print()
    print_summary(results, console)
    report = infra_error_report(results)
    if report:
        console.print(f"\n[bold red]{report}[/bold red]")
    console.print(f"\nDetailed results: {json_path}")
    console.print(f"Markdown summary: {md_path}")


if __name__ == "__main__":
    asyncio.run(main())
