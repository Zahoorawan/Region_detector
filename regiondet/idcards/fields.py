"""Fake card details: English details from Faker (MIT licence), Urdu names from our own lists.

ID numbers use our own invented format SPC-XXXX-XXXX-X (letters + digits), which no real
card uses - in particular it is not the CNIC 5-7-1 digit pattern.
"""
from __future__ import annotations

import random
import string
from datetime import date, timedelta

from faker import Faker

_fakers: dict[str, Faker] = {}


def faker(locale: str, seed: int) -> Faker:
    if locale not in _fakers:
        try:
            _fakers[locale] = Faker(locale)
        except AttributeError:  # locale not shipped with this Faker version
            _fakers[locale] = Faker("en_US")
    f = _fakers[locale]
    f.seed_instance(seed)
    return f


def fake_id_number(rng: random.Random) -> str:
    a = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(4))
    b = "".join(rng.choice(string.digits) for _ in range(4))
    return f"SPC-{a}-{b}-{rng.choice(string.ascii_uppercase)}"


def fake_date(rng: random.Random, start: int, end: int) -> str:
    d = date(start, 1, 1) + timedelta(days=rng.randint(0, (date(end, 12, 31) - date(start, 1, 1)).days))
    return d.strftime("%d.%m.%Y")


# Faker has no Urdu locale, so Urdu names are made from these common given names and family
# names (our own lists), combined at random.
URDU_GIVEN = ["احمد", "سارہ", "عمر", "زینب", "بلال", "عائشہ", "حسن", "فاطمہ", "علی", "مریم", "حمزہ", "آمنہ",
              "عثمان", "حرا", "فیصل", "نادیہ", "کامران", "صبا", "یاسر", "ثنا", "طارق", "رابعہ"]
URDU_FAMILY = ["خان", "ملک", "حسین", "رضا", "اکرم", "قریشی", "شیخ", "چوہدری", "بٹ", "مرزا", "صدیقی",
               "انصاری", "نقوی", "جعفری", "اعوان", "راجپوت"]


def make_fields(rng: random.Random, seed: int, locales=("en_US",)) -> dict:
    en = faker(locales[0] if locales else "en_US", seed)
    name = en.name()
    name_ur = f"{rng.choice(URDU_GIVEN)} {rng.choice(URDU_FAMILY)}"
    city = en.city()
    return {
        "name": name.upper()[:28],
        "name_ur": name_ur,
        "id_number": fake_id_number(rng),
        "dob": fake_date(rng, 1955, 2006),
        "expiry": fake_date(rng, 2027, 2036),
        "address": f"{rng.randint(1, 999)} {en.street_name()}, {city}"[:34],
    }


def alternative_value(field: str, current: str, rng: random.Random, seed: int) -> str:
    """A different value for the same field - what a fraudster would write instead."""
    for k in range(10):
        new = make_fields(rng, seed + 7919 * (k + 1))[field]
        if new != current:
            return new
    return current[::-1]
