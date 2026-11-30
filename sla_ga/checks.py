"""Small input checks shared by config.py, schedule.py and scoring.py.

One copy, so every file accepts and rejects the same values. NumPy numbers count
(np.int64 seeds from a sweep, np.float64 rates), but bools and non-finite values don't.
"""

import math
import numbers


def require(ok: bool, message: str) -> None:
    """Raise ValueError(message) unless ok."""
    if not ok:
        raise ValueError(message)


def is_int(value: object) -> bool:
    """True for a whole number (int or NumPy int), but not a bool (bool is a subclass of int)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def is_number(value: object) -> bool:
    """True for a finite int or float (Python or NumPy), but not a bool, NaN or infinity."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)
