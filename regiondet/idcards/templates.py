"""Invented mock ID card templates.

These designs are made up for this project. They do not copy the Pakistan CNIC or any real
government, university or company card: no real emblems, no real names of issuers, and an
ID-number format that no real card uses. Every card carries a large SPECIMEN mark, which the
renderer always draws (there is no switch to turn it off).

Coordinates are fractions of the card (x0, y0, x1, y1) so cards can be drawn at any size.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Template:
    name: str
    issuer: str                     # invented issuer line shown at the top
    title: str                      # invented card title
    bg: tuple                       # main background colour
    band: tuple                     # header band colour
    accent: tuple
    text: tuple = (25, 25, 35)
    photo_box: tuple = (0.04, 0.24, 0.30, 0.86)
    fields: dict = field(default_factory=dict)   # field name -> (x0, y0, x1, y1)
    urdu_fields: tuple = ("name_ur",)
    pattern: str = "waves"          # background security-style pattern: waves | dots | lines | grid


TEMPLATES = [
    Template(
        name="aurora_resident", issuer="SPECIMEN STATE OF AURORA (FICTIONAL)", title="Resident Card - SAMPLE",
        bg=(226, 240, 233), band=(32, 104, 84), accent=(214, 160, 52), pattern="waves",
        fields={
            "name": (0.34, 0.27, 0.95, 0.36), "name_ur": (0.34, 0.37, 0.95, 0.47),
            "id_number": (0.34, 0.50, 0.80, 0.58), "dob": (0.34, 0.61, 0.62, 0.69),
            "expiry": (0.64, 0.61, 0.95, 0.69), "address": (0.34, 0.72, 0.95, 0.80),
        },
    ),
    Template(
        name="meridian_member", issuer="MERIDIAN CIVIC LEAGUE - DEMO", title="Member Identity (Mock)",
        bg=(236, 236, 248), band=(54, 58, 140), accent=(200, 70, 90), pattern="dots",
        photo_box=(0.68, 0.22, 0.95, 0.82),
        fields={
            "name": (0.05, 0.26, 0.64, 0.35), "name_ur": (0.05, 0.36, 0.64, 0.46),
            "id_number": (0.05, 0.50, 0.55, 0.58), "dob": (0.05, 0.62, 0.32, 0.70),
            "expiry": (0.35, 0.62, 0.64, 0.70), "address": (0.05, 0.73, 0.64, 0.81),
        },
    ),
    Template(
        name="sundial_student", issuer="SUNDIAL INSTITUTE OF NOWHERE (INVENTED)", title="Student Card - SPECIMEN",
        bg=(250, 244, 228), band=(176, 90, 30), accent=(60, 60, 60), pattern="lines",
        fields={
            "name": (0.34, 0.26, 0.95, 0.35), "name_ur": (0.34, 0.36, 0.95, 0.46),
            "id_number": (0.34, 0.49, 0.75, 0.57), "dob": (0.34, 0.60, 0.62, 0.68),
            "expiry": (0.64, 0.60, 0.95, 0.68), "address": (0.34, 0.71, 0.95, 0.79),
        },
    ),
    Template(
        name="harbor_permit", issuer="HARBOR ZONE AUTHORITY - TEST ONLY", title="Access Permit (Not Valid)",
        bg=(232, 238, 246), band=(20, 40, 70), accent=(40, 150, 200), pattern="grid",
        photo_box=(0.05, 0.22, 0.29, 0.80),
        fields={
            "name": (0.33, 0.24, 0.95, 0.33), "name_ur": (0.33, 0.34, 0.95, 0.44),
            "id_number": (0.33, 0.47, 0.78, 0.55), "dob": (0.33, 0.58, 0.60, 0.66),
            "expiry": (0.63, 0.58, 0.95, 0.66), "address": (0.33, 0.69, 0.95, 0.77),
        },
    ),
]

LABELS = {"name": "Name", "name_ur": "", "id_number": "Ref No", "dob": "Born", "expiry": "Valid to",
          "address": "Addr"}
