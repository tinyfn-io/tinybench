"""TinyBench task definitions.

Each task is a question an LLM *should* be able to answer but empirically
gets wrong without tools. The suite is hardened against frontier reasoning
models: longer payloads (encoding, counting), values chosen against
memorization, half-hour timezone offsets, odd financial terms, and two-step
chains whose steps are individually trivial with tools but whose unaided
error compounds. Ground truth is computed here with the Python stdlib,
fully independent of the TinyFn server, so grading favors neither condition.

Each task's `category` names the TinyFn MCP category server that contains
every tool the task needs (mounted at {TINYFN_MCP_BASE}/{category}/) —
chained tasks stay within one category.
"""

from __future__ import annotations

import base64
import codecs
import hashlib
import ipaddress
import math
import re
import statistics
import urllib.parse
import zlib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo


# ---------------------------------------------------------------------------
# Answer checkers. Each receives the extracted "ANSWER: ..." value.
# ---------------------------------------------------------------------------

def _clean(s: str) -> str:
    return s.strip().strip("`\"'").rstrip(".").strip()


def exact(expected: str, case_sensitive: bool = False) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        a, e = _clean(answer), _clean(expected)
        if not case_sensitive:
            a, e = a.lower(), e.lower()
        return a == e
    return check


def integer(expected: int) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        cleaned = _clean(answer).replace(",", "").replace(" ", "").replace("_", "")
        try:
            return int(cleaned) == expected
        except ValueError:
            return False
    return check


def numeric(expected: float, tol: float) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        m = re.search(r"-?\d[\d,]*\.?\d*", _clean(answer))
        if not m:
            return False
        try:
            return abs(float(m.group().replace(",", "")) - expected) <= tol
        except ValueError:
            return False
    return check


def hex_value(expected: str) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        a = _clean(answer).lower().removeprefix("0x")
        return a == expected.lower()
    return check


def contains_word(expected: str) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        return expected.lower() in _clean(answer).lower()
    return check


def numbers_close(expected: list[float], tol: float) -> Callable[[str], bool]:
    """Extract all numbers from the answer and compare positionally."""
    def check(answer: str) -> bool:
        found = [float(x) for x in re.findall(r"-?\d+\.?\d*", _clean(answer))]
        if len(found) != len(expected):
            return False
        return all(abs(f - e) <= tol for f, e in zip(found, expected))
    return check


# ---------------------------------------------------------------------------
# Ground-truth helpers
# ---------------------------------------------------------------------------

def _nth_prime(n: int) -> int:
    sieve_limit = 120000  # 8641st prime is ~89k, comfortably below
    sieve = bytearray([1]) * sieve_limit
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(sieve_limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(sieve[i * i :: i]))
    primes = [i for i, p in enumerate(sieve) if p]
    return primes[n - 1]


def _collatz_length(n: int) -> int:
    length = 1
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        length += 1
    return length


def _business_days_inclusive(start: date, end: date) -> int:
    count, current = 0, start
    while current <= end:
        if current.weekday() < 5:
            count += 1
        current += timedelta(days=1)
    return count


def _add_business_days(start: date, days: int) -> date:
    current, added = start, 0
    while added < days:
        current += timedelta(days=1)
        if current.weekday() < 5:
            added += 1
    return current


def _luhn_valid(number: str) -> bool:
    digits = [int(d) for d in number]
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


def _rgb_to_hsl(hex_color: str) -> list[float]:
    import colorsys
    hc = hex_color.lstrip("#")
    r, g, b = (int(hc[i : i + 2], 16) / 255 for i in (0, 2, 4))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return [round(h * 360), round(s * 100), round(l * 100)]


def _invert_hex(hex_color: str) -> str:
    hc = hex_color.lstrip("#")
    return "".join(f"{255 - int(hc[i:i+2], 16):02x}" for i in (0, 2, 4))


def _wcag_contrast(c1: str, c2: str) -> float:
    def lum(hex_color: str) -> float:
        hc = hex_color.lstrip("#")
        def adjust(c: float) -> float:
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        r, g, b = (adjust(int(hc[i : i + 2], 16) / 255) for i in (0, 2, 4))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    l1, l2 = lum(c1), lum(c2)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    la1, la2 = math.radians(lat1), math.radians(lat2)
    dla = math.radians(lat2 - lat1)
    dlo = math.radians(lon2 - lon1)
    a = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2
    return 6371 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

@dataclass
class Task:
    id: str
    category: str  # TinyFn MCP category server holding the relevant tool(s)
    prompt: str
    expected: str  # human-readable expected answer, for reports
    check: Callable[[str], bool] = field(repr=False)


_ANSWER_SUFFIX = (
    "\n\nEnd your response with a single line in exactly this format:\n"
    "ANSWER: <value>"
)


def _task(id: str, category: str, prompt: str, expected: str,
          check: Callable[[str], bool]) -> Task:
    return Task(id=id, category=category, prompt=prompt + _ANSWER_SUFFIX,
                expected=expected, check=check)


TASKS: list[Task] = []

# --- datetime -------------------------------------------------------------

_ts = 1793416337
_ts_dow = datetime.fromtimestamp(_ts, tz=timezone.utc).strftime("%A")
TASKS.append(_task(
    "unix-weekday", "datetime",
    f"On what day of the week does unix timestamp {_ts} (seconds) fall, "
    "in UTC? Give the weekday name.",
    _ts_dow, contains_word(_ts_dow),
))

_dt2 = datetime(2087, 3, 15, 7, 26, 53, tzinfo=timezone.utc)
TASKS.append(_task(
    "iso-to-unix", "datetime",
    "What is the unix timestamp in seconds for 2087-03-15T07:26:53 UTC? "
    "Give the integer.",
    str(int(_dt2.timestamp())), integer(int(_dt2.timestamp())),
))

_days_between = (date(2033, 10, 9) - date(1907, 6, 18)).days
TASKS.append(_task(
    "days-between-century", "datetime",
    "How many days elapse from 1907-06-18 to 2033-10-09? "
    "(The count of days you would add to the first date to reach the second.) "
    "Give the integer.",
    str(_days_between), integer(_days_between),
))

_plus10k = (date(1997, 8, 29) + timedelta(days=10000)).isoformat()
TASKS.append(_task(
    "add-10000-days", "datetime",
    "What is the date exactly 10,000 days after 1997-08-29? Give it as YYYY-MM-DD.",
    _plus10k, exact(_plus10k),
))

_week_edge = date(2032, 1, 3).isocalendar()
TASKS.append(_task(
    "iso-week-edge", "datetime",
    "What is the ISO 8601 week number of the date 2032-01-03? "
    "(Careful: early January can belong to the previous ISO year.) "
    "Give the week number as an integer.",
    str(_week_edge[1]), integer(_week_edge[1]),
))

_dow_hist = date(1834, 11, 27).strftime("%A")
TASKS.append(_task(
    "weekday-1834", "datetime",
    "What day of the week was November 27, 1834 (Gregorian calendar)? "
    "Give the weekday name.",
    _dow_hist, contains_word(_dow_hist),
))

# --- time (timezones + business days) --------------------------------------

_lh = datetime(2025, 10, 5, 3, 0, tzinfo=ZoneInfo("Australia/Lord_Howe"))
_stj = _lh.astimezone(ZoneInfo("America/St_Johns")).strftime("%Y-%m-%d %H:%M")
TASKS.append(_task(
    "tz-half-hour-dst", "time",
    "It is 2025-10-05 03:00 on Lord Howe Island (Australia/Lord_Howe — note "
    "its unusual 30-minute DST shift began earlier that morning). What are "
    "the date and time in St. John's, Newfoundland (America/St_Johns) at that "
    "same moment? Give it as YYYY-MM-DD HH:MM (24-hour).",
    _stj, exact(_stj),
))

_ktm = datetime(2026, 1, 15, 9, 20, tzinfo=ZoneInfo("Asia/Kathmandu"))
_cha = _ktm.astimezone(ZoneInfo("Pacific/Chatham")).strftime("%Y-%m-%d %H:%M")
TASKS.append(_task(
    "tz-kathmandu-chatham", "time",
    "It is 2026-01-15 09:20 in Kathmandu (Asia/Kathmandu, UTC+05:45). What "
    "are the date and time in the Chatham Islands (Pacific/Chatham, which "
    "observes DST in January) at that same moment? "
    "Give it as YYYY-MM-DD HH:MM (24-hour).",
    _cha, exact(_cha),
))

_bd_add = _add_business_days(date(2023, 5, 15), 1000).isoformat()
TASKS.append(_task(
    "add-1000-business-days", "time",
    "What is the date exactly 1,000 business days (Monday through Friday, "
    "no holidays) after 2023-05-15? Give it as YYYY-MM-DD.",
    _bd_add, exact(_bd_add),
))

# --- hash ------------------------------------------------------------------

_md5_input = "TinyBench: models still can't hash 🔐"
_md5 = hashlib.md5(_md5_input.encode()).hexdigest()
TASKS.append(_task(
    "md5", "hash",
    f"What is the MD5 hash of the exact string \"{_md5_input}\" (UTF-8, no "
    "trailing newline)? Give it as lowercase hex.",
    _md5, hex_value(_md5),
))

_sha_input = "Deterministic tools beat confident vibes, 100% of the time."
_sha256 = hashlib.sha256(_sha_input.encode()).hexdigest()
TASKS.append(_task(
    "sha256", "hash",
    f"What is the SHA-256 hash of the exact string \"{_sha_input}\" (UTF-8, "
    "no trailing newline)? Give it as lowercase hex.",
    _sha256, hex_value(_sha256),
))

_crc_input = "The 44th byte of this sentence is exactly where the checksum breaks."
_crc = zlib.crc32(_crc_input.encode()) & 0xFFFFFFFF
TASKS.append(_task(
    "crc32", "hash",
    f"What is the CRC32 checksum of the exact string \"{_crc_input}\" (UTF-8)? "
    "Give it as an unsigned decimal integer.",
    str(_crc), integer(_crc),
))

# --- encode ----------------------------------------------------------------

_b64_input = ("Zoë & François ordered 3 cafés ☕, 2 crêpes 🥞, and 1 jalapeño "
              "quesadilla — total: €47.85 (incl. 19% VAT). Their Übermensch "
              "waiter, señor Müller-Ávila, added a 12.5% tip → final: €53.83; "
              "receipt №0042/B, table 7, 19:34 CEST 🧾✓")
_b64 = base64.b64encode(_b64_input.encode()).decode()
TASKS.append(_task(
    "base64-encode", "encode",
    f"Base64-encode the exact string \"{_b64_input}\" (UTF-8 bytes, standard "
    "base64 alphabet with padding). Give the encoded string.",
    _b64, exact(_b64, case_sensitive=True),
))

_b64_plain = "Order #58291-C shipped 2026-08-29T14:07:33Z via DHL; tracking 1Z999AA10123456784, 11.38 kg, declared value $2,417.06 — signature required (ref: RMA-77813/xq)."
_b64_blob = base64.b64encode(_b64_plain.encode()).decode()
TASKS.append(_task(
    "base64-decode", "encode",
    f"Decode this standard base64 string to text: {_b64_blob} "
    "Give the decoded string exactly.",
    _b64_plain, exact(_b64_plain, case_sensitive=True),
))

# Kept deliberately benign: long ROT13 output is high-entropy gibberish, and
# earlier phrasings tripped provider content filters on some models.
_rot13_input = ("The quick brown fox jumps over 13 lazy dogs, then packs five "
                "dozen liquor jugs and my box with six gray quails. Amazingly "
                "few discotheques provide jukeboxes; the jay, pig, fox, zebra "
                "and my wolves quack! Sixty zippers were quickly picked from "
                "the woven jute bag by that jovial member of the fine squad.")
_rot13 = codecs.encode(_rot13_input, "rot13")
TASKS.append(_task(
    "rot13", "encode",
    f"Apply ROT13 to the exact string \"{_rot13_input}\" (only ASCII letters "
    "a-z/A-Z rotate; digits, spaces and punctuation are unchanged; case is "
    "preserved). Give the result.",
    _rot13, exact(_rot13, case_sensitive=True),
))

_url_input = "q=naïve café&filter=price<€50&tags=50% off+more&path=/a b/c?"
_url_encoded = urllib.parse.quote(_url_input, safe="")
TASKS.append(_task(
    "url-encode", "encode",
    f"Percent-encode (URL-encode) the exact string \"{_url_input}\" so that "
    "every reserved and non-ASCII character is encoded (UTF-8, %20 for space, "
    "no characters treated as safe except letters, digits, '-', '.', '_', '~'). "
    "Give the encoded string.",
    _url_encoded, exact(_url_encoded),
))

_hexenc_input = "TinyBench 2026: 40 tasks, 8 models, 0 excuses!"
_hexenc = _hexenc_input.encode().hex()
TASKS.append(_task(
    "hex-encode", "encode",
    f"Convert the exact string \"{_hexenc_input}\" to its UTF-8 bytes written "
    "as lowercase hex (no spaces, no 0x prefix). Give the hex string.",
    _hexenc, hex_value(_hexenc),
))

# --- convert ---------------------------------------------------------------

_mi_km = 341.7789 * 1.609344
TASKS.append(_task(
    "miles-to-km", "convert",
    "Convert 341.7789 miles to kilometers using the exact factor "
    "1 mile = 1.609344 km. Give the result rounded to 4 decimal places.",
    f"{_mi_km:.4f}", numeric(_mi_km, 0.0002),
))

_l_ukgal = 47.3081 / 4.54609
TASKS.append(_task(
    "liters-to-uk-gallons", "convert",
    "Convert 47.3081 liters to imperial (UK) gallons "
    "(1 UK gallon = 4.54609 liters exactly). "
    "Give the result rounded to 4 decimal places.",
    f"{_l_ukgal:.4f}", numeric(_l_ukgal, 0.0002),
))

_dec_hex = format(9007199254741, "x")
TASKS.append(_task(
    "dec-to-hex", "convert",
    "Convert the decimal number 9007199254741 to hexadecimal. "
    "Give lowercase hex without a 0x prefix.",
    _dec_hex, hex_value(_dec_hex),
))

_hmac_key = "tinybench-secret-key"
_hmac_msg = "verify me, don't vibe me"
import hmac as _hmac_mod
_hmac = _hmac_mod.new(_hmac_key.encode(), _hmac_msg.encode(), hashlib.sha256).hexdigest()
TASKS.append(_task(
    "hmac-sha256", "hash",
    f"What is the HMAC-SHA256 of the message \"{_hmac_msg}\" with key "
    f"\"{_hmac_key}\" (both UTF-8)? Give it as lowercase hex.",
    _hmac, hex_value(_hmac),
))

# --- math ------------------------------------------------------------------

_fact47 = math.factorial(47)
TASKS.append(_task(
    "factorial-47", "math",
    "What is 47! (47 factorial), exactly? Give the full integer.",
    str(_fact47), integer(_fact47),
))

_product = 987654321987 * 876543219876
TASKS.append(_task(
    "big-multiply", "math",
    "Compute 987654321987 × 876543219876 exactly. Give the full integer.",
    str(_product), integer(_product),
))

_gcd = math.gcd(987654312, 456789024)
TASKS.append(_task(
    "gcd", "math",
    "What is the greatest common divisor of 987654312 and 456789024? "
    "Give the integer.",
    str(_gcd), integer(_gcd),
))

# --- number ----------------------------------------------------------------

_p8641 = _nth_prime(8641)
TASKS.append(_task(
    "nth-prime", "number",
    "What is the 8641st prime number (2 is the 1st)? Give the integer.",
    str(_p8641), integer(_p8641),
))

_collatz = _collatz_length(704623)
TASKS.append(_task(
    "collatz-length", "number",
    "Consider the Collatz sequence starting at 704623 (halve if even, else "
    "3n+1, stopping at 1). How many terms does the sequence contain, "
    "counting both the starting 704623 and the final 1? Give the integer.",
    str(_collatz), integer(_collatz),
))

# --- color -----------------------------------------------------------------

_inv = _invert_hex("#7C3AED")
_inv_hsl = _rgb_to_hsl(_inv)
TASKS.append(_task(
    "invert-then-hsl", "color",
    "Invert the color #7C3AED (replace each RGB channel c with 255−c), then "
    "convert the inverted color to HSL. Give the HSL as three integers "
    "\"H, S, L\" where H is degrees (0-360) and S and L are percentages, "
    "each rounded to the nearest integer.",
    f"{_inv_hsl[0]}, {_inv_hsl[1]}, {_inv_hsl[2]}", numbers_close(_inv_hsl, 1.0),
))

_contrast = _wcag_contrast("#6B8E23", "#2F4F4F")
TASKS.append(_task(
    "contrast-ratio", "color",
    "What is the WCAG 2.x contrast ratio between #6B8E23 and #2F4F4F? "
    "Give the ratio as a number rounded to 2 decimal places (e.g. 2.47).",
    f"{_contrast:.2f}", numeric(_contrast, 0.03),
))

# --- validate --------------------------------------------------------------

_cc19_base = "601156273391205431"  # 18 digits; find the valid check digit, then break it
for _d in "0123456789":
    if _luhn_valid(_cc19_base + _d):
        _cc19 = _cc19_base + str((int(_d) + 5) % 10)  # off-by-five: invalid
        break
assert not _luhn_valid(_cc19)
TASKS.append(_task(
    "luhn-19-digit", "validate",
    f"Does the 19-digit number {_cc19} pass the Luhn checksum (the algorithm "
    "used for card numbers)? Answer exactly \"yes\" or \"no\".",
    "no", exact("no"),
))

# --- string ----------------------------------------------------------------

_count_str = (
    "Throughout the thirtieth month, the throng thought the weather rather "
    "worthy: thunder in the north, a thaw in the south, and then, three "
    "further thankless Thursdays with neither warmth nor threat. "
    "Nonetheless, the youths gathered lengthy anthems, though the "
    "thousandth anthem, they thought, was thoroughly worth the bother."
)
_th_count = _count_str.lower().count("th")
TASKS.append(_task(
    "count-th", "string",
    "Count how many times the substring \"th\" (case-insensitive, "
    "non-overlapping, counted anywhere inside words) appears in this exact "
    f"text:\n\n{_count_str}\n\nGive the integer.",
    str(_th_count), integer(_th_count),
))

# --- stats -----------------------------------------------------------------

_sd_data = [14.7, 3.2, 21.9, 8.4, 17.1, 5.8, 26.3, 11.6, 9.9, 19.2,
            2.7, 15.5, 23.8, 7.3, 12.1, 28.6, 4.4, 16.8, 10.2, 20.5,
            6.1, 24.9, 13.4, 1.8, 18.7, 8.8, 22.2, 5.5, 27.4, 11.1]
_sd = statistics.stdev(_sd_data)
TASKS.append(_task(
    "sample-stddev", "stats",
    "What is the sample standard deviation (n−1 in the denominator) of: "
    f"{', '.join(map(str, _sd_data))}? Give the result rounded to 4 decimal places.",
    f"{_sd:.4f}", numeric(_sd, 0.0005),
))

_cx = [2.1, 4.7, 5.3, 7.8, 9.2, 11.6, 13.1, 15.9, 17.4, 19.8]
_cy = [3.4, 5.1, 4.9, 8.7, 8.2, 13.5, 12.8, 14.1, 18.3, 17.6]
_corr = statistics.correlation(_cx, _cy)
TASKS.append(_task(
    "pearson-correlation", "stats",
    "What is the Pearson correlation coefficient between "
    f"x = [{', '.join(map(str, _cx))}] and y = [{', '.join(map(str, _cy))}]? "
    "Give the result rounded to 4 decimal places.",
    f"{_corr:.4f}", numeric(_corr, 0.0005),
))

_pct_data = sorted([31, 4, 17, 26, 9, 44, 12, 38, 22, 7, 15, 41, 29])
_k = 0.375 * (len(_pct_data) - 1)
_p375 = _pct_data[int(_k)] + (_k - int(_k)) * (
    _pct_data[min(int(_k) + 1, len(_pct_data) - 1)] - _pct_data[int(_k)])
TASKS.append(_task(
    "percentile-37-5", "stats",
    "What is the 37.5th percentile of [31, 4, 17, 26, 9, 44, 12, 38, 22, 7, "
    "15, 41, 29] using linear interpolation between closest ranks "
    "(the method where k = p/100 × (n−1) indexes the sorted data)? "
    "Give the result rounded to 3 decimal places.",
    f"{_p375:.3f}", numeric(_p375, 0.002),
))

_gm_data = [3.7, 12.4, 0.85, 27.1, 6.6, 1.93, 14.8, 9.2]
_gm = statistics.geometric_mean(_gm_data)
TASKS.append(_task(
    "geometric-mean", "stats",
    "What is the geometric mean of "
    f"[{', '.join(map(str, _gm_data))}]? Give the result rounded to 4 decimal places.",
    f"{_gm:.4f}", numeric(_gm, 0.0005),
))

# --- finance ---------------------------------------------------------------

_loan_r = 7.135 / 100 / 12
_loan_n = 289
_loan_p = 437250
_loan_pmt = _loan_p * (_loan_r * (1 + _loan_r) ** _loan_n) / ((1 + _loan_r) ** _loan_n - 1)
TASKS.append(_task(
    "loan-payment", "finance",
    "What is the monthly payment on a $437,250 loan at 7.135% annual "
    "interest amortized over 289 months (standard amortization formula, "
    "monthly compounding)? Give the dollar amount rounded to 2 decimal places.",
    f"{_loan_pmt:.2f}", numeric(_loan_pmt, 0.02),
))

_ci_amount = 23517.42 * (1 + 0.0531 / 365) ** (365 * 11)
TASKS.append(_task(
    "compound-daily", "finance",
    "If $23,517.42 earns 5.31% annual interest compounded daily (365 "
    "periods per year, no leap-day adjustment) for 11 years, what is the "
    "final amount? Give the dollar amount rounded to 2 decimal places.",
    f"{_ci_amount:.2f}", numeric(_ci_amount, 0.05),
))

# --- geo -------------------------------------------------------------------

_hav = _haversine_km(-13.4092, 47.9273, 61.2377, -149.8631)
TASKS.append(_task(
    "haversine", "geo",
    "Using the haversine formula with mean Earth radius 6371 km, what is the "
    "great-circle distance in kilometers between (-13.4092, 47.9273) and "
    "(61.2377, -149.8631)? Give the distance rounded to the nearest kilometer.",
    f"{round(_hav)}", numeric(_hav, 3.0),
))

# --- ip --------------------------------------------------------------------

_bcast = str(ipaddress.ip_network("172.19.201.77/21", strict=False).broadcast_address)
TASKS.append(_task(
    "broadcast-address", "ip",
    "What is the broadcast address of the IPv4 network that contains the "
    "host 172.19.201.77 with a /21 prefix?",
    _bcast, exact(_bcast),
))

# --- regex -----------------------------------------------------------------

_re_text = (
    "the committee successfully assessed the puzzling shipping bottleneck; "
    "meanwhile a happier, littler rabbit hopped past the yellow trellis, "
    "carrying three glossy apples, a wobbly ladder, and one small banana "
    "for the attentive gardener sitting off the mossy footpath"
)
_re_pattern = r"\b[a-z]*([a-z])\1[a-z]*\b"
_re_count = len(re.findall(_re_pattern, _re_text))
TASKS.append(_task(
    "regex-double-letters", "regex",
    f"How many non-overlapping matches does the regex {_re_pattern} find in "
    "the text below? (Each match is a whole word containing at least one "
    "doubled letter; a word matches at most once.)\n\n"
    f"{_re_text}\n\nGive the integer.",
    str(_re_count), integer(_re_count),
))

# --- health ----------------------------------------------------------------

_bmr = (10 * 68.2) + (6.25 * 165.4) - (5 * 34) - 161
_tdee = _bmr * 1.55
TASKS.append(_task(
    "bmr-tdee", "health",
    "Using the Mifflin-St Jeor equation, compute the BMR of a female, "
    "68.2 kg, 165.4 cm tall, 34 years old, then multiply by an activity "
    "factor of 1.55 to get daily calories (TDEE). "
    "Give the TDEE rounded to the nearest whole calorie.",
    f"{round(_tdee)}", numeric(_tdee, 1.0),
))


CATEGORIES = sorted({t.category for t in TASKS})


if __name__ == "__main__":
    for t in TASKS:
        print(f"{t.id:24s} [{t.category:9s}] expected: {t.expected}")
    print(f"\n{len(TASKS)} tasks across {len(CATEGORIES)} categories: "
          f"{', '.join(CATEGORIES)}")
