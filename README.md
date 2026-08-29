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
| anthropic/claude-opus-5 | 35/40 · 88% | **40/40 · 100%** |
| openai/gpt-5.5 | 34/40 · 85% | **40/40 · 100%** |
| x-ai/grok-4.6 | 34/40 · 85% | **40/40 · 100%** |
| google/gemini-3.1-pro-preview | 33/40 · 82% | **40/40 · 100%** |
| anthropic/claude-sonnet-5 | 32/40 · 80% | 39/40 · 98% |
| google/gemini-3.7-flash | 30/40 · 75% | **40/40 · 100%** |
| anthropic/claude-haiku-4.5 | 11/40 · 28% | 38/40 · 95% |
| openai/gpt-5.4-mini | 10/40 · 25% | **40/40 · 100%** |

Aggregate: **68.4% unaided (219/320) -> 99.1% with tools (317/320).**

Nothing here is memorizable:

- **0/8** solved MD5, SHA-256, or HMAC-SHA256 unaided — every model fabricated a
  well-formed digest instead of declining.
- **1/8** got CRC32, the 8641st prime, or ROT13 of a 60-word passage.
- **3/8** produced a byte-exact Base64 encoding of a 200-character unicode
  string. gemini-3.1-pro held for 264 characters, then flipped one byte.
- Even the strongest unaided model (claude-opus-5, 88%) miscounted `th`
  occurrences in a 60-word passage by one.

The three tool-condition misses are reported as-is, not excluded:
claude-sonnet-5's ROT13 run hit a provider content filter (high-entropy output,
not a tool failure), and claude-haiku-4.5 mis-transcribed one character of a
correct Base64 tool result and miscounted a correct regex result.

### The benchmark keeps score on both sides of the API

Building this suite exposed three real bugs in TinyFn itself, all since fixed
and deployed — the tasks that caught them are still in the suite:

| Bug | Effect |
|---|---|
| `time/convert` resolved timezones from a fixed-offset table with a silent UTC fallback | IANA names like `Europe/London` converted wrong; DST ignored |
| `math/multiply` parsed operands as `float` | products above 2^53 came back wrong (off by ~1.8e10 on 12-digit operands) |
| `length/mi-to-km`, `km-to-mi`, `speed/mph-to-kph`, `kph-to-mph` used rounded factors | wrong in the 4th decimal the endpoints return |

Raw per-evaluation results (every prompt, answer, tool-call count, and error)
are in [`results/`](results/); `results/combined.md` has the merged
per-task matrix.

## Task suite (40 tasks, 16 categories)

| Category | Tasks |
|---|---|
| datetime | weekday of a unix timestamp, ISO->unix in 2087, days across a 126-year span, date + 10,000 days, an ISO week-number edge case, a weekday in 1834 |
| time | Lord Howe Island (30-minute DST) -> St. John's, Kathmandu (UTC+05:45) -> Chatham Islands, date + 1,000 business days |
| hash | MD5, SHA-256, HMAC-SHA256, CRC32 of novel strings |
| encode | Base64 encode/decode of long unicode payloads, ROT13 of a 60-word passage, URL-encode, hex-encode |
| convert | miles->km, liters->UK gallons, decimal->hex of a 13-digit number |
| math | 47! exactly, 12-digit x 12-digit multiplication, GCD of 9-digit numbers |
| number | the 8641st prime, Collatz length from 704623 (504 steps) |
| color | invert a hex color *then* convert to HSL, WCAG contrast ratio |
| validate | Luhn check on a 19-digit number |
| string | counting "th" in a 60-word passage |
| stats | sample stddev of 30 values, Pearson correlation, 37.5th percentile (interpolated), geometric mean |
| finance | 289-month amortization, daily-compounded interest over 11 years |
| geo | haversine between arbitrary coordinates |
| ip | broadcast address of a /21 |
| regex | counting whole words containing a doubled letter |
| health | Mifflin-St Jeor BMR *then* TDEE |

Several tasks are two-step chains (invert *then* convert; BMR *then* TDEE):
each step is trivial with a tool, and unaided error compounds across them.

Run `uv run python tasks.py` to list every task with its expected answer.
Ground truth is computed at import time with the Python standard library —
fully independent of the TinyFn server, so grading favors neither condition.

## Reproduce it

```bash
git clone https://github.com/tinyfn-io/tinybench && cd tinybench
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
