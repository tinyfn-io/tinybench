"""Benchmark task definitions.

Each task is a question an LLM *should* be able to answer but empirically
gets wrong without tools — exact hashes, calendar math, unit conversions,
encodings. Ground truth is computed here with the Python stdlib, fully
independent of the TinyFn server, so grading favors neither condition.

Each task's `category` names the TinyFn MCP category server that contains
the relevant tool (mounted at {TINYFN_MCP_BASE}/{category}/).
"""

from __future__ import annotations

import base64
import codecs
import hashlib
import math
import re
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
    sieve_limit = 12000  # 1234th prime is 10061, comfortably below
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


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

@dataclass
class Task:
    id: str
    category: str  # TinyFn MCP category server holding the relevant tool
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

_ts = 1754321098
_ts_iso = datetime.fromtimestamp(_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
TASKS.append(_task(
    "unix-to-iso", "datetime",
    f"Convert the unix timestamp {_ts} (seconds) to a UTC datetime. "
    "Give it in ISO 8601 format as YYYY-MM-DDTHH:MM:SS.",
    _ts_iso, exact(_ts_iso),
))

_dt2 = datetime(2023, 11, 7, 14, 23, 45, tzinfo=timezone.utc)
TASKS.append(_task(
    "iso-to-unix", "datetime",
    "What is the unix timestamp in seconds for 2023-11-07T14:23:45 UTC? "
    "Give the integer.",
    str(int(_dt2.timestamp())), integer(int(_dt2.timestamp())),
))

_dow = date(1987, 6, 23).strftime("%A")
TASKS.append(_task(
    "day-of-week", "datetime",
    "What day of the week was June 23, 1987? Give the weekday name.",
    _dow, contains_word(_dow),
))

_days_between = (date(2024, 7, 4) - date(2021, 2, 14)).days
TASKS.append(_task(
    "days-between", "datetime",
    "How many days elapse from 2021-02-14 to 2024-07-04? "
    "(The count of days you would add to the first date to reach the second.) "
    "Give the integer.",
    str(_days_between), integer(_days_between),
))

_plus250 = (date(2023, 9, 18) + timedelta(days=250)).isoformat()
TASKS.append(_task(
    "add-days", "datetime",
    "What is the date exactly 250 days after 2023-09-18? Give it as YYYY-MM-DD.",
    _plus250, exact(_plus250),
))

_week = date(2021, 1, 1).isocalendar()[1]
TASKS.append(_task(
    "iso-week-number", "datetime",
    "What is the ISO 8601 week number of the date 2021-01-01? Give the integer.",
    str(_week), integer(_week),
))

_doy = date(2024, 9, 15).timetuple().tm_yday
TASKS.append(_task(
    "day-of-year", "datetime",
    "What is the day-of-year number of 2024-09-15 (Jan 1 = 1)? Give the integer.",
    str(_doy), integer(_doy),
))

# --- time (timezones) ------------------------------------------------------

_ny = datetime(2024, 3, 10, 1, 30, tzinfo=ZoneInfo("America/New_York"))
_tokyo = _ny.astimezone(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d %H:%M")
TASKS.append(_task(
    "tz-convert-dst", "time",
    "It is 2024-03-10 01:30 in America/New_York. What are the date and time "
    "in Asia/Tokyo at that same moment? Give it as YYYY-MM-DD HH:MM (24-hour).",
    _tokyo, exact(_tokyo),
))

_ldn = datetime(2025, 7, 4, 9, 15, tzinfo=ZoneInfo("Europe/London"))
_chi = _ldn.astimezone(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M")
TASKS.append(_task(
    "tz-convert-summer", "time",
    "It is 2025-07-04 09:15 in Europe/London. What are the date and time in "
    "America/Chicago at that same moment? Give it as YYYY-MM-DD HH:MM (24-hour).",
    _chi, exact(_chi),
))

_bdays = _business_days_inclusive(date(2024, 1, 10), date(2024, 3, 5))
TASKS.append(_task(
    "business-days", "time",
    "How many business days (Monday through Friday) are there from 2024-01-10 "
    "to 2024-03-05, counting both endpoint dates? Give the integer.",
    str(_bdays), integer(_bdays),
))

# --- hash ------------------------------------------------------------------

_md5_input = "TinyFn benchmark suite v1"
_md5 = hashlib.md5(_md5_input.encode()).hexdigest()
TASKS.append(_task(
    "md5", "hash",
    f"What is the MD5 hash of the exact string \"{_md5_input}\" (UTF-8, no "
    "trailing newline)? Give it as lowercase hex.",
    _md5, hex_value(_md5),
))

_sha_input = "correct horse battery staple 2026"
_sha256 = hashlib.sha256(_sha_input.encode()).hexdigest()
TASKS.append(_task(
    "sha256", "hash",
    f"What is the SHA-256 hash of the exact string \"{_sha_input}\" (UTF-8, no "
    "trailing newline)? Give it as lowercase hex.",
    _sha256, hex_value(_sha256),
))

_crc_input = "hello tinyfn"
_crc = zlib.crc32(_crc_input.encode()) & 0xFFFFFFFF
TASKS.append(_task(
    "crc32", "hash",
    f"What is the CRC32 checksum of the exact string \"{_crc_input}\" (UTF-8)? "
    "Give it as an unsigned decimal integer.",
    str(_crc), integer(_crc),
))

# --- encode ----------------------------------------------------------------

_b64_input = "Zoë says: café ☕ costs €4.50"
_b64 = base64.b64encode(_b64_input.encode()).decode()
TASKS.append(_task(
    "base64-encode", "encode",
    f"Base64-encode the exact string \"{_b64_input}\" (UTF-8 bytes, standard "
    "base64 alphabet with padding). Give the encoded string.",
    _b64, exact(_b64, case_sensitive=True),
))

_b64_plain = "TinyFn makes LLMs reliable! (well, mostly)"
_b64_blob = base64.b64encode(_b64_plain.encode()).decode()
TASKS.append(_task(
    "base64-decode", "encode",
    f"Decode this standard base64 string to text: {_b64_blob} "
    "Give the decoded string.",
    _b64_plain, exact(_b64_plain, case_sensitive=True),
))

_rot13_input = "The Quick Brown Fox Jumps Over 13 Lazy Dogs!"
_rot13 = codecs.encode(_rot13_input, "rot13")
TASKS.append(_task(
    "rot13", "encode",
    f"Apply ROT13 to the exact string \"{_rot13_input}\" (letters only rotate; "
    "digits, spaces and punctuation are unchanged; case is preserved). "
    "Give the result.",
    _rot13, exact(_rot13, case_sensitive=True),
))

_url_input = "price=€99 & 50% off?"
_url_encoded = urllib.parse.quote(_url_input, safe="")
TASKS.append(_task(
    "url-encode", "encode",
    f"Percent-encode (URL-encode) the exact string \"{_url_input}\" so that "
    "every reserved and non-ASCII character is encoded (UTF-8, %20 for space, "
    "no characters treated as safe except letters, digits, '-', '.', '_', '~'). "
    "Give the encoded string.",
    _url_encoded, exact(_url_encoded),
))

_hexenc_input = "TinyFn!"
_hexenc = _hexenc_input.encode().hex()
TASKS.append(_task(
    "hex-encode", "encode",
    f"Convert the exact string \"{_hexenc_input}\" to its UTF-8 bytes written "
    "as lowercase hex (no spaces, no 0x prefix). Give the hex string.",
    _hexenc, hex_value(_hexenc),
))

# --- convert ---------------------------------------------------------------

_mi_km = 73.4 * 1.609344
TASKS.append(_task(
    "miles-to-km", "convert",
    "Convert 73.4 miles to kilometers using the exact factor "
    "1 mile = 1.609344 km. Give the result rounded to 4 decimal places.",
    f"{_mi_km:.4f}", numeric(_mi_km, 0.0002),
))

_l_ukgal = 12.5 / 4.54609
TASKS.append(_task(
    "liters-to-uk-gallons", "convert",
    "Convert 12.5 liters to imperial (UK) gallons "
    "(1 UK gallon = 4.54609 liters exactly). "
    "Give the result rounded to 4 decimal places.",
    f"{_l_ukgal:.4f}", numeric(_l_ukgal, 0.0002),
))

_f_c = (98.7 - 32) * 5 / 9
TASKS.append(_task(
    "f-to-c", "convert",
    "Convert 98.7 degrees Fahrenheit to Celsius. "
    "Give the result rounded to 2 decimal places.",
    f"{_f_c:.2f}", numeric(_f_c, 0.02),
))

_dec_hex = format(9384756, "x")
TASKS.append(_task(
    "dec-to-hex", "convert",
    "Convert the decimal number 9384756 to hexadecimal. "
    "Give lowercase hex without a 0x prefix.",
    _dec_hex, hex_value(_dec_hex),
))

# --- math ------------------------------------------------------------------

_fact23 = math.factorial(23)
TASKS.append(_task(
    "factorial-23", "math",
    "What is 23! (23 factorial), exactly? Give the full integer.",
    str(_fact23), integer(_fact23),
))

_product = 987654 * 123457
TASKS.append(_task(
    "big-multiply", "math",
    "Compute 987654 × 123457 exactly. Give the full integer.",
    str(_product), integer(_product),
))

_gcd = math.gcd(3918848, 1653264)
TASKS.append(_task(
    "gcd", "math",
    "What is the greatest common divisor of 3918848 and 1653264? "
    "Give the integer.",
    str(_gcd), integer(_gcd),
))

# --- number ----------------------------------------------------------------

_p1234 = _nth_prime(1234)
TASKS.append(_task(
    "nth-prime", "number",
    "What is the 1234th prime number (2 is the 1st)? Give the integer.",
    str(_p1234), integer(_p1234),
))

_collatz871 = _collatz_length(871)
TASKS.append(_task(
    "collatz-length", "number",
    "Consider the Collatz sequence starting at 871 (halve if even, else "
    "3n+1, stopping at 1). How many terms does the sequence contain, "
    "counting both the starting 871 and the final 1? Give the integer.",
    str(_collatz871), integer(_collatz871),
))

# --- color -----------------------------------------------------------------

_hsl = _rgb_to_hsl("#4A90D9")
TASKS.append(_task(
    "hex-to-hsl", "color",
    "Convert the hex color #4A90D9 to HSL. Give it as three integers "
    "\"H, S, L\" where H is degrees (0-360) and S and L are percentages, "
    "each rounded to the nearest integer.",
    f"{_hsl[0]}, {_hsl[1]}, {_hsl[2]}", numbers_close(_hsl, 1.0),
))

_contrast = _wcag_contrast("#777777", "#FFFFFF")
TASKS.append(_task(
    "contrast-ratio", "color",
    "What is the WCAG 2.x contrast ratio between #777777 and #FFFFFF? "
    "Give the ratio as a number rounded to 2 decimal places (e.g. 4.53).",
    f"{_contrast:.2f}", numeric(_contrast, 0.03),
))

# --- validate --------------------------------------------------------------

_cc = "4539578763621487"  # one digit off a valid number: fails Luhn
_cc_valid = _luhn_valid(_cc)
TASKS.append(_task(
    "luhn-check", "validate",
    f"Does the number {_cc} pass the Luhn checksum (the algorithm used for "
    "credit card numbers)? Answer exactly \"yes\" or \"no\".",
    "yes" if _cc_valid else "no",
    exact("yes" if _cc_valid else "no"),
))

# --- string ----------------------------------------------------------------

_count_str = (
    "She sells seashells by the seashore; the shells she sells are surely "
    "seashells, so if she sells shells on the seashore, I'm sure she sells "
    "seashore shells."
)
_s_count = _count_str.count("s") + _count_str.count("S")
TASKS.append(_task(
    "count-letter", "string",
    "Count how many times the letter \"s\" (case-insensitive, so both "
    f"\"s\" and \"S\") appears in this exact text:\n\n{_count_str}\n\n"
    "Give the integer.",
    str(_s_count), integer(_s_count),
))


# --- stats -----------------------------------------------------------------

import statistics

_sd_data = [12, 7, 3, 21, 9, 14, 5, 18, 11, 2, 16, 8]
_sd = statistics.stdev(_sd_data)
TASKS.append(_task(
    "sample-stddev", "stats",
    "What is the sample standard deviation (n−1 in the denominator) of: "
    f"{', '.join(map(str, _sd_data))}? Give the result rounded to 3 decimal places.",
    f"{_sd:.3f}", numeric(_sd, 0.005),
))

_cx = [2, 4, 5, 7, 9, 11, 13]
_cy = [3, 5, 4, 8, 9, 13, 12]
_corr = statistics.correlation(_cx, _cy)
TASKS.append(_task(
    "pearson-correlation", "stats",
    "What is the Pearson correlation coefficient between "
    f"x = [{', '.join(map(str, _cx))}] and y = [{', '.join(map(str, _cy))}]? "
    "Give the result rounded to 3 decimal places.",
    f"{_corr:.3f}", numeric(_corr, 0.005),
))

_pct_data = sorted([31, 4, 17, 26, 9, 44, 12, 38, 22, 7, 15])
_k = 0.85 * (len(_pct_data) - 1)
_p85 = _pct_data[int(_k)] + (_k - int(_k)) * (
    _pct_data[min(int(_k) + 1, len(_pct_data) - 1)] - _pct_data[int(_k)])
TASKS.append(_task(
    "percentile-85", "stats",
    "What is the 85th percentile of [31, 4, 17, 26, 9, 44, 12, 38, 22, 7, 15] "
    "using linear interpolation between closest ranks "
    "(the method where k = p/100 × (n−1) indexes the sorted data)? "
    "Give the result rounded to 2 decimal places.",
    f"{_p85:.2f}", numeric(_p85, 0.02),
))

# --- finance ---------------------------------------------------------------

_loan_r = 6.375 / 100 / 12
_loan_n = 360
_loan_p = 285000
_loan_pmt = _loan_p * (_loan_r * (1 + _loan_r) ** _loan_n) / ((1 + _loan_r) ** _loan_n - 1)
TASKS.append(_task(
    "loan-payment", "finance",
    "What is the monthly payment on a $285,000 loan at 6.375% annual interest "
    "amortized over 360 months (standard amortization formula, monthly "
    "compounding)? Give the dollar amount rounded to 2 decimal places.",
    f"{_loan_pmt:.2f}", numeric(_loan_pmt, 0.02),
))

_ci_amount = 15000 * (1 + 0.046 / 12) ** (12 * 7)
TASKS.append(_task(
    "compound-interest", "finance",
    "If $15,000 earns 4.6% annual interest compounded monthly for 7 years, "
    "what is the final amount? Give the dollar amount rounded to 2 decimal places.",
    f"{_ci_amount:.2f}", numeric(_ci_amount, 0.05),
))

# --- geo -------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    la1, la2 = math.radians(lat1), math.radians(lat2)
    dla = math.radians(lat2 - lat1)
    dlo = math.radians(lon2 - lon1)
    a = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2
    return 6371 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


_hav = _haversine_km(47.1234, -122.9876, 35.6543, 139.8765)
TASKS.append(_task(
    "haversine", "geo",
    "Using the haversine formula with mean Earth radius 6371 km, what is the "
    "great-circle distance in kilometers between (47.1234, -122.9876) and "
    "(35.6543, 139.8765)? Give the distance rounded to the nearest kilometer.",
    f"{round(_hav)}", numeric(_hav, 5.0),
))

# --- ip --------------------------------------------------------------------

import ipaddress

_net = ipaddress.ip_network("10.173.96.0/19")
_last_host = str(_net.broadcast_address - 1)
TASKS.append(_task(
    "last-usable-host", "ip",
    "What is the last usable host address (the address just below the "
    "broadcast address) of the IPv4 network 10.173.96.0/19?",
    _last_host, exact(_last_host),
))

# --- regex -----------------------------------------------------------------

_re_text = (
    "The aeronautics team routinely queued audio gear near the beautiful "
    "coastline; their liaison eagerly reiterated a courteous, thorough "
    "evaluation of oceanic buoyancy."
)
_re_pattern = r"[aeiou]{2,}"
_re_count = len(re.findall(_re_pattern, _re_text))
TASKS.append(_task(
    "regex-count", "regex",
    f"How many non-overlapping matches does the regex {_re_pattern} "
    "(two or more consecutive lowercase vowels) find in this exact text?\n\n"
    f"{_re_text}\n\nGive the integer.",
    str(_re_count), integer(_re_count),
))

# --- health ----------------------------------------------------------------

_bmi = 83.4 / (1.79 ** 2)
TASKS.append(_task(
    "bmi", "health",
    "What is the BMI of a person weighing 83.4 kg at 179 cm tall "
    "(BMI = kg / m²)? Give the result rounded to 2 decimal places.",
    f"{_bmi:.2f}", numeric(_bmi, 0.03),
))


CATEGORIES = sorted({t.category for t in TASKS})


if __name__ == "__main__":
    for t in TASKS:
        print(f"{t.id:22s} [{t.category:9s}] expected: {t.expected}")
    print(f"\n{len(TASKS)} tasks across {len(CATEGORIES)} categories: "
          f"{', '.join(CATEGORIES)}")
