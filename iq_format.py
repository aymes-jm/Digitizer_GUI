#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Formats d'enregistrement IQ du projet digitizer.

Deux formats bruts entrelacés I/Q little-endian sont supportés :

* ``int16_le``   : I0, Q0, ... en entiers signés 16 bits (4 octets/sample) ;
* ``float32_le`` : I0, Q0, ... en flottants 32 bits normalisés (8 octets/sample).

Pour ``float32_le``, les valeurs sont normalisées dans [-1, 1] et le
descripteur utilise ``scale = 1.0`` et ``full_scale = 1.0``. Pour
``int16_le``, ``scale = full_scale = 32767.0``.
"""

from __future__ import annotations

FORMAT_INT16 = "int16_le"
FORMAT_FLOAT32 = "float32_le"
FORMATS = (FORMAT_INT16, FORMAT_FLOAT32)

_FLOAT_ALIASES = {
    "float32", "float32_le", "float32le", "float32_le_interleaved_iq",
    "complex64", "complex64_le", "f32", "cf32", "c8",
}


def normalize_format(value) -> str:
    """Retourne le format canonique ; int16_le par défaut."""
    if value is None:
        return FORMAT_INT16
    key = str(value).strip().lower().replace("-", "_")
    if key in _FLOAT_ALIASES or key.startswith(
        ("float32", "complex64", "f32", "cf32")
    ):
        return FORMAT_FLOAT32
    return FORMAT_INT16


def is_float_format(value) -> bool:
    return normalize_format(value) == FORMAT_FLOAT32


def bytes_per_complex_sample(value) -> int:
    return 8 if is_float_format(value) else 4


def bytes_per_value(value) -> int:
    """Taille d'une composante I ou Q."""
    return 4 if is_float_format(value) else 2


def dtype(value) -> str:
    return "<f4" if is_float_format(value) else "<i2"


def full_scale(value) -> float:
    return 1.0 if is_float_format(value) else 32767.0


def scale(value) -> float:
    return 1.0 if is_float_format(value) else 32767.0


def display_name(value) -> str:
    return "float32 LE" if is_float_format(value) else "int16 LE"
