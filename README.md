# TinyBench

**Frontier LLMs are trivially wrong.**

TinyBench is a small, sharp benchmark: 40 tasks that are trivial for a computer
and unreliable for a language model — exact hashes, calendar arithmetic,
DST-boundary timezone conversions, encodings, unit conversions, big-integer
math, statistics, loan amortization, subnetting.

Every model runs every task twice with identical prompts and an identical grader:

- **unaided** — the model answers from its own reasoning, no tools
- **with TinyFn** — the model additionally gets the relevant
  [TinyFn](https://tinyfn.io) MCP category server
  (e.g. `https://api.tinyfn.io/mcp/hash/`) as a toolset

Live results: **[tinyfn.io/tinybench](https://tinyfn.io/tinybench)**

## Results (August 2026)

| Model | Unaided | With TinyFn |
|---|---|---|
| google/gemini-3.1-pro-preview | 38/40 · 95% | **40/40 · 100%** |
| openai/gpt-5.5 | 38/40 · 95% | **40/40 · 100%** |
| anthropic/claude-opus-5 | 36/40 · 90% | **40/40 · 100%** |
| anthropic/claude-sonnet-5 | 36/40 · 90% | **40/40 · 100%** |
| google/gemini-3.7-flash | 36/40 · 90% | **40/40 · 100%** |
| x-ai/grok-4.6 | 36/40 · 90% | **40/40 · 100%** |
| openai/gpt-5.4-mini | 23/40 · 58% | **40/40 · 100%** |
| anthropic/claude-haiku-4.5 | 22/40 · 55% | **40/40 · 100%** |

Aggregate: **82.8% unaided → 100% with tools.** All 8 models fabricated both
MD5 and SHA-256 digests unaided (0/8 on each). The initial run's only two
tool-condition misses traced to a timezone bug the benchmark itself caught in
TinyFn's `time/convert` endpoint (silent UTC fallback for IANA names); after
fixing and redeploying, those evaluations were rerun and passed
(`results/run-20260829T183057Z.json`).

Raw per-evaluation results (every prompt, answer, tool-call count, and error)
are in [`results/`](results/); `results/combined.md` has the merged
per-task matrix.

## Task suite (40 tasks, 16 categories)

| Category | Tasks |
|---|---|
| datetime | unix↔ISO conversion, day of week, days between dates, date + N days, ISO week number, day of year |
| time | timezone conversion across a DST boundary, London→Chicago, business-day counting |
| hash | MD5, SHA-256, CRC32 of novel strings |
| encode | Base64 encode (unicode: `Zoë … ☕ … €`), Base64 decode, ROT13, URL-encode, hex-encode |
| convert | miles→km, liters→UK gallons, °F→°C, decimal→hex |
| math | 23! exactly, 6-digit multiplication, GCD |
| number | 1234th prime, Collatz sequence length |
| color | hex→HSL, WCAG contrast ratio |
| validate | Luhn check on an invalid card number |
| string | letter counting in a sibilant sentence |
| stats | sample stddev, Pearson correlation, 85th percentile (interpolated) |
| finance | 30-year mortgage payment, monthly-compounded interest |
| geo | haversine distance between arbitrary coordinates |
| ip | last usable host of a /19 |
| regex | counting matches of a vowel-run pattern |
| health | BMI to 2 decimal places |

Run `uv run python tasks.py` to list every task with its expected answer.
Ground truth is computed at import time with the Python standard library —
fully independent of the TinyFn server, so grading favors neither condition.

## Reproduce it

```bash
git clone https://github.com/alexjacobs08/tinybench && cd tinybench
cp .env.example .env   # add your OpenRouter key + a free TinyFn key (tinyfn.io)
uv sync
uv run harness.py                                   # default models, all tasks
uv run harness.py --models openai/gpt-5.5           # any OpenRouter slug
uv run harness.py --tasks md5 sha256 tz-convert-dst # subset
uv run harness.py --conditions baseline             # no-tools only
uv run harness.py --list                            # show the task suite
uv run report.py results/run-*.json                 # merge runs → combined.md
```

Each run writes `results/run-<timestamp>.json` (full per-run detail) and
`results/summary-<timestamp>.md` (accuracy table + per-task ✅/❌ matrix).

## How grading works

Each prompt ends with `ANSWER: <value>` formatting instructions; the harness
extracts the last such line and grades with a per-task checker (exact match,
integer match, numeric tolerance, or hex normalization) — verbose models
aren't penalized for showing work, and lucky prose mentions don't count.
Tool-call counts are taken from the message history, verifying the tool
condition actually used the tools.

## License

MIT — see [LICENSE](LICENSE).
