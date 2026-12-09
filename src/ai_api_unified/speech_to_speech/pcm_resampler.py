"""
Streaming sample-rate conversion for 16-bit mono PCM speech.

Speech-to-speech sessions let a caller pick 8, 16, or 24 kHz audio on every
engine, while each model takes and speaks only some of those rates. The
session converts at its edge with this class, so an engine always sees its
model's own rates and the caller always sees the rates it asked for.

Each output sample is a windowed-sinc filter (Kaiser window, about 60 dB of
stopband rejection) evaluated at that sample's position in the input. The
filter's cutoff follows the lower of the two rates: when reducing the rate
it removes what the new rate cannot carry, so nothing above the new Nyquist
limit folds back into the voice band, and when raising the rate it removes
the images interpolation would add. At 8 kHz the passband reaches about
3 kHz, the telephone band. It uses only the standard library; measured on
an Apple-silicon laptop, one second of audio converts in 5 to 8 ms of CPU
on Python 3.12 and later (10 to 14 ms on 3.11), about 1% of a core for
each direction of a session. The filter looks ahead about 1.5 ms of audio,
which it holds until the next chunk arrives.
"""

from __future__ import annotations

import math
import sys
from array import array
from collections.abc import Callable, Sequence
from math import gcd
from operator import mul

# Filter half-width, in samples of the lower of the two rates. Wider means a
# sharper cutoff at more CPU per sample.
FILTER_HALF_WIDTH_LOW_RATE_SAMPLES: int = 12
# Cutoff as a fraction of the lower rate's Nyquist limit: 3.5 kHz at 8 kHz.
FILTER_CUTOFF_FRACTION: float = 0.875
# Kaiser window shape for about 60 dB of stopband rejection.
KAISER_BETA: float = 5.65
INT16_MIN: int = -32768
INT16_MAX: int = 32767


def _bessel_i0(float_x: float) -> float:
    """The zeroth-order modified Bessel function, by its power series."""
    float_sum: float = 1.0
    float_term: float = 1.0
    float_half: float = float_x / 2.0
    # Loop until the terms stop mattering; 30 terms covers beta below 10.
    for int_k in range(1, 30):
        float_term *= (float_half / int_k) ** 2
        float_sum += float_term
    # Normal return with the series sum.
    return float_sum


def _sumprod_function() -> Callable[[Sequence[float], Sequence[int]], float]:
    """math.sumprod on Python 3.12+, else an equivalent built from map."""
    callable_sumprod: Callable[..., float] | None = getattr(math, "sumprod", None)
    if callable_sumprod is not None:
        # Early return with the C implementation.
        return callable_sumprod
    # Normal return with the fallback.
    return lambda coefficients, window: sum(map(mul, coefficients, window))


_SUMPROD: Callable[[Sequence[float], Sequence[int]], float] = _sumprod_function()


class PcmResampler:
    """
    Converts a stream of 16-bit little-endian mono PCM chunks from one
    sample rate to another, carrying state between chunks so chunk
    boundaries do not click and chunk sizes do not change the output.
    """

    def __init__(self, int_rate_in: int, int_rate_out: int) -> None:
        """
        Args:
            int_rate_in: Sample rate of the audio passed to `convert`.
            int_rate_out: Sample rate of the audio `convert` returns.

        Raises:
            ValueError: A rate is not positive.
        """
        if int_rate_in <= 0 or int_rate_out <= 0:
            raise ValueError("Sample rates must be positive.")
        int_divisor: int = gcd(int_rate_in, int_rate_out)
        self.int_rate_in: int = int_rate_in
        self.int_rate_out: int = int_rate_out
        # Output sample n sits at input position n * down / up.
        self._int_up: int = int_rate_out // int_divisor
        self._int_down: int = int_rate_in // int_divisor
        # Filter half-width in input samples: K before and K after.
        int_rate_low: int = min(int_rate_in, int_rate_out)
        self._int_half_width: int = math.ceil(
            FILTER_HALF_WIDTH_LOW_RATE_SAMPLES * int_rate_in / int_rate_low
        )
        self._list_coefficients: list[list[float]] = (
            []
            if self.is_identity
            else self._design_filters(
                FILTER_CUTOFF_FRACTION * int_rate_low / 2.0 / int_rate_in
            )
        )
        self._list_carry: list[int] = []
        self._int_phase: int = 0
        self._bytes_pending: bytes = b""
        self.reset()

    def reset(self) -> None:
        """
        Drops any held audio and starts a new stream, for audio the caller
        has discarded (an interrupted reply).
        """
        # Input samples not yet fully used. It starts with K - 1 zeros so
        # the first output sample is centered on the first input sample.
        self._list_carry = [0] * (self._int_half_width - 1)
        # Position of the next output sample's window start, in 1/up input
        # samples, counted from the first sample of the carried buffer.
        self._int_phase = 0
        # An odd trailing byte, held until its sample's second byte comes.
        self._bytes_pending = b""

    def flush(self) -> bytes:
        """
        Ends the stream: returns the output still held for look-ahead (the
        last ~1.5 ms), as if silence followed, then starts a new stream.

        Returns:
            The remaining PCM at `int_rate_out`; empty when nothing is held.
        """
        if self.is_identity:
            # Early return: nothing is ever held.
            return b""
        int_real_length: int = len(self._list_carry)
        list_buffer: list[int] = self._list_carry + [0] * self._int_half_width
        list_out: list[int] = []
        int_up: int = self._int_up
        int_window: int = 2 * self._int_half_width
        int_phase: int = self._int_phase
        # Loop while the next output sample is centered on held audio, not
        # on the silence padding after it.
        while int_phase // int_up + self._int_half_width - 1 < int_real_length:
            int_start, int_fraction = divmod(int_phase, int_up)
            float_value: float = _SUMPROD(
                self._list_coefficients[int_fraction],
                list_buffer[int_start : int_start + int_window],
            )
            list_out.append(min(INT16_MAX, max(INT16_MIN, round(float_value))))
            int_phase += self._int_down
        self.reset()
        result: array[int] = array("h", list_out)
        if sys.byteorder == "big":
            result.byteswap()
        # Normal return with the held output.
        return result.tobytes()

    @property
    def is_identity(self) -> bool:
        """True when the rates match, so `convert` returns its input."""
        # Normal return with the comparison.
        return self.int_rate_in == self.int_rate_out

    def _design_filters(self, float_cutoff: float) -> list[list[float]]:
        """
        One coefficient vector per output phase: the windowed sinc sampled
        at the input samples around an output sample `phase / up` of the
        way from one input sample to the next, scaled to unity gain.

        Args:
            float_cutoff: Cutoff in cycles per input sample.
        """
        int_half: int = self._int_half_width
        float_i0_beta: float = _bessel_i0(KAISER_BETA)
        list_filters: list[list[float]] = []
        # Loop over the output phases.
        for int_phase in range(self._int_up):
            float_offset: float = int_phase / self._int_up
            list_taps: list[float] = []
            # Loop over the window: input samples center-(K-1) .. center+K.
            for int_tap in range(2 * int_half):
                float_x: float = (int_tap - (int_half - 1)) - float_offset
                float_ratio: float = float_x / int_half
                float_window: float = (
                    _bessel_i0(KAISER_BETA * math.sqrt(1.0 - float_ratio**2))
                    / float_i0_beta
                    if abs(float_ratio) < 1.0
                    else 0.0
                )
                float_arg: float = 2.0 * float_cutoff * float_x
                float_sinc: float = (
                    1.0
                    if float_arg == 0.0
                    else math.sin(math.pi * float_arg) / (math.pi * float_arg)
                )
                list_taps.append(float_sinc * float_window)
            float_gain: float = sum(list_taps)
            list_filters.append([tap / float_gain for tap in list_taps])
        # Normal return with the per-phase filters.
        return list_filters

    def convert(self, pcm: bytes) -> bytes:
        """
        Converts one chunk.

        Args:
            pcm: 16-bit little-endian mono PCM at `int_rate_in`.

        Returns:
            PCM at `int_rate_out`. A chunk too short to place an output
            sample returns empty bytes; its samples carry to the next.
        """
        if self.is_identity:
            # Early return: nothing to convert.
            return pcm
        bytes_whole: bytes = self._bytes_pending + pcm
        int_odd: int = len(bytes_whole) % 2
        self._bytes_pending = bytes_whole[len(bytes_whole) - int_odd :]
        samples: array[int] = array("h")
        samples.frombytes(bytes_whole[: len(bytes_whole) - int_odd])
        if sys.byteorder == "big":
            samples.byteswap()
        list_buffer: list[int] = self._list_carry + samples.tolist()
        list_out: list[int] = []
        int_up: int = self._int_up
        int_down: int = self._int_down
        int_window: int = 2 * self._int_half_width
        list_coefficients: list[list[float]] = self._list_coefficients
        int_phase: int = self._int_phase
        int_length: int = len(list_buffer)
        # Loop while the next output sample's whole window is in the buffer.
        while int_phase // int_up + int_window <= int_length:
            int_start, int_fraction = divmod(int_phase, int_up)
            float_value: float = _SUMPROD(
                list_coefficients[int_fraction],
                list_buffer[int_start : int_start + int_window],
            )
            list_out.append(min(INT16_MAX, max(INT16_MIN, round(float_value))))
            int_phase += int_down
        # Consume no more than the buffer holds: a step past its end keeps
        # the rest of the skip in the phase for the next chunk.
        int_consumed: int = min(int_phase // int_up, int_length)
        self._list_carry = list_buffer[int_consumed:]
        self._int_phase = int_phase - int_consumed * int_up
        result: array[int] = array("h", list_out)
        if sys.byteorder == "big":
            result.byteswap()
        # Normal return with the converted PCM.
        return result.tobytes()


def native_sample_rate(int_rate: int, list_native_rates: list[int]) -> int:
    """
    The model-side rate a caller's rate is converted to: the rate itself when
    the model takes it, else the lowest native rate above it, else the
    highest native rate.

    Args:
        int_rate: The caller's sample rate.
        list_native_rates: Rates the model takes or speaks without
            conversion; empty means any rate.

    Returns:
        The sample rate to use on the provider side.
    """
    if not list_native_rates or int_rate in list_native_rates:
        # Early return: no conversion.
        return int_rate
    list_higher: list[int] = sorted(
        rate for rate in list_native_rates if rate > int_rate
    )
    # Normal return with the nearest rate that keeps the caller's bandwidth.
    return list_higher[0] if list_higher else max(list_native_rates)


__all__ = ["PcmResampler", "native_sample_rate"]
