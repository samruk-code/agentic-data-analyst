"""Finds personal data by its form: email addresses, card numbers, and phone numbers.

This is the second layer, for uploaded files and free text. Personal data in the database is
protected by column grants: see tools/sensitivity.py. Names have no form to look for.
"""

import re
from typing import Any

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Not part of a longer number or a decimal. Real card numbers start with 3 to 6.
_CARD = re.compile(r"(?<![\d.])[3-6]\d{3}(?:[ -]?\d){9,15}(?![\d.]?\d)")
# Only forms that dates, amounts, and IDs never have: +49 30 1234567, (555) 123-4567.
_PHONE = re.compile(
    r"(?<![\w+])\+(?:[ .()-]?\d){8,15}(?!\d)"
    r"|(?<!\w)\(\d{3}\) ?\d{3}[ .-]\d{4}\b"
    r"|(?<![\w.-])\d{3}[.-]\d{3}[.-]\d{4}(?![\w-])"
)
_LONG_NUMBER = 10**12


def _is_card(match: re.Match) -> bool:
    digits = [int(char) for char in match.group() if char.isdigit()]
    doubled = [digit * 2 - 9 * (digit > 4) for digit in digits[-2::-2]]
    return (sum(digits[-1::-2]) + sum(doubled)) % 10 == 0


def scrub(text: str) -> str:
    text = _EMAIL.sub("[email removed]", text)
    text = _CARD.sub(lambda match: "[card removed]" if _is_card(match) else match.group(), text)
    return _PHONE.sub("[phone removed]", text)


def scrub_data(value: Any) -> Any:
    """The same for nested JSON-like data. Keys are column names, which files also supply."""
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, int) and not isinstance(value, bool) and value >= _LONG_NUMBER:
        cleaned = scrub(str(value))
        return value if cleaned == str(value) else cleaned
    if isinstance(value, dict):
        return {scrub(k) if isinstance(k, str) else k: scrub_data(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [scrub_data(item) for item in value]
    return value
