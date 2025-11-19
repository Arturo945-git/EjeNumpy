import math

import numpy as np
import pytest

from numpy._core._float16_tests import float16 as h

# Helpers

FLOAT16_PZERO = np.uint16(0x0000)
FLOAT16_NZERO = np.uint16(0x8000)
FLOAT16_ONE = np.uint16(0x3C00)
FLOAT16_NEGONE = np.uint16(0xBC00)
FLOAT16_PINF = np.uint16(0x7C00)
FLOAT16_NINF = np.uint16(0xFC00)
FLOAT16_NAN = np.uint16(0x7E00)
FLOAT16_MAX = np.uint16(0x7BFF)


def f16_from_bits(bits: np.uint16) -> np.float16:
    return np.array(bits, dtype=np.uint16).view(np.float16)


def f32_from_bits(bits: np.uint32) -> np.float32:
    return np.array(bits, dtype=np.uint32).view(np.float32)


def f64_from_bits(bits: np.uint64) -> np.float64:
    return np.array(bits, dtype=np.uint64).view(np.float64)


def bits_from_f16(x: np.float16) -> np.uint16:
    return np.array(x, dtype=np.float16).view(np.uint16)


def bits_from_f32(x: np.float32) -> np.uint32:
    return np.array(x, dtype=np.float32).view(np.uint32)


def bits_from_f64(x: np.float64) -> np.uint64:
    return np.array(x, dtype=np.float64).view(np.uint64)


def numpy_float16_from_bits(bits: np.uint16) -> np.float32:
    """Interpret half bits as float16, cast to float32."""
    return f16_from_bits(bits).astype(np.float32)


def numpy_float16_to_bits_from_f32(x: np.float32) -> np.uint16:
    """Reference: float32 -> float16 (NumPy) -> half bits."""
    return x.astype(np.float16).view(np.uint16)


def numpy_float16_to_bits_from_f64(x: np.float64) -> np.uint16:
    """Reference: float64 -> float16 (NumPy) -> half bits."""
    return x.astype(np.float16).view(np.uint16)


def numpy_half_nextafter(x_bits: np.uint16, y_bits: np.uint16) -> np.uint16:
    x = f16_from_bits(x_bits)
    y = f16_from_bits(y_bits)
    res = np.nextafter(x, y, dtype=np.float16)
    return bits_from_f16(res)


def numpy_half_spacing(x_bits: np.uint16) -> np.uint16:
    x = f16_from_bits(x_bits)
    res = np.spacing(x).astype(np.float16)
    return bits_from_f16(res)


def assert_isnan(x):
    assert isinstance(x, (float, np.floating))
    assert np.isnan(x)


# float16 -> float
@pytest.mark.parametrize("bits", [
    FLOAT16_PZERO,
    FLOAT16_NZERO,
    FLOAT16_ONE,
    FLOAT16_NEGONE,
    FLOAT16_PINF,
    FLOAT16_NINF,
    FLOAT16_NAN,
    FLOAT16_MAX,
    np.uint16(0x0001),
    np.uint16(0x03FF),
    np.uint16(0x0400),
])
def test_float16_to_float(bits):
    got = h.float16_to_float(bits)
    expected = numpy_float16_from_bits(bits)
    if np.isnan(expected):
        assert_isnan(got)
    else:
        assert got == np.float32(expected)

# float16 -> double
@pytest.mark.parametrize("bits", [
    FLOAT16_PZERO,
    FLOAT16_NZERO,
    FLOAT16_ONE,
    FLOAT16_NEGONE,
    FLOAT16_PINF,
    FLOAT16_NINF,
    FLOAT16_NAN,
    FLOAT16_MAX,
    np.uint16(0x0001),
    np.uint16(0x03FF),
    np.uint16(0x0400),
])
def test_float16_to_double(bits):
    got = h.float16_to_double(bits)
    expected = numpy_float16_from_bits(bits).astype(np.float64)
    if np.isnan(expected):
        assert_isnan(got)
    else:
        assert got == expected

# double -> float16
@pytest.mark.parametrize("doubles", [
    np.float64(0.0),
    np.float64(-0.0),
    np.float64(1.0),
    np.float64(-1.0),
    np.float64(0.5),
    np.float64(65504.0),
    np.float64(1e-7),
    np.float64(-1e-7),
    np.float64(np.inf),
    np.float64(-np.inf),
    np.float64(np.nan),
])
def test_double_to_float16(doubles):
    got = np.uint16(h.double_to_float16(doubles))
    expected = numpy_float16_to_bits_from_f64(doubles)

    if np.isnan(doubles):
        assert (got & np.uint16(0x7C00)) == np.uint16(0x7C00)
        assert (got & np.uint16(0x03FF)) != np.uint16(0)
    else:
        assert got == expected

# float -> float16
@pytest.mark.parametrize("floats", [
    np.float32(0.0),
    np.float32(-0.0),
    np.float32(1.0),
    np.float32(-1.0),
    np.float32(0.5),
    np.float32(65504.0),
    np.float32(1e-7),
    np.float32(-1e-7),
    np.float32(np.inf),
    np.float32(-np.inf),
    np.float32(np.nan),
])
def test_float_to_float16(floats):
    got = np.uint16(h.float_to_float16(floats))
    expected = numpy_float16_to_bits_from_f32(floats)

    if np.isnan(floats):
        assert (got & np.uint16(0x7C00)) == np.uint16(0x7C00)
        assert (got & np.uint16(0x03FF)) != np.uint16(0)
    else:
        assert got == expected
