"""Tests for the speech-to-speech PCM sample-rate converter."""

from __future__ import annotations

import math
from array import array

import pytest

from ai_api_unified.speech_to_speech.pcm_resampler import (
    PcmResampler,
    native_sample_rate,
)


def _tone(int_rate: int, float_seconds: float, float_hertz: float = 440.0) -> bytes:
    int_count: int = int(int_rate * float_seconds)
    return array(
        "h",
        [
            int(8000 * math.sin(2 * math.pi * float_hertz * index / int_rate))
            for index in range(int_count)
        ],
    ).tobytes()


def _samples(pcm: bytes) -> list[int]:
    values: array[int] = array("h")
    values.frombytes(pcm)
    return values.tolist()


class TestPcmResampler:
    def test_matching_rates_return_the_input(self) -> None:
        resampler = PcmResampler(16000, 16000)
        pcm = _tone(16000, 0.1)
        assert resampler.is_identity and resampler.convert(pcm) is pcm

    @pytest.mark.parametrize(
        ("int_in", "int_out"),
        [(16000, 24000), (24000, 16000), (8000, 24000), (24000, 8000), (8000, 16000)],
    )
    def test_one_second_in_is_one_second_out(self, int_in: int, int_out: int) -> None:
        resampler = PcmResampler(int_in, int_out)
        int_out_samples = len(resampler.convert(_tone(int_in, 1.0))) // 2
        # The last few samples wait for the next chunk.
        assert int_out - 4 <= int_out_samples <= int_out

    @pytest.mark.parametrize(("int_in", "int_out"), [(16000, 24000), (24000, 16000)])
    def test_chunking_does_not_change_the_output(
        self, int_in: int, int_out: int
    ) -> None:
        pcm = _tone(int_in, 0.5)
        whole = PcmResampler(int_in, int_out).convert(pcm)
        resampler = PcmResampler(int_in, int_out)
        # 32 ms chunks, plus odd splits that cut a sample in half.
        list_chunks: list[bytes] = []
        int_offset = 0
        for int_size in [1023, 1, 768, 3, 1531] * 20:
            list_chunks.append(
                resampler.convert(pcm[int_offset : int_offset + int_size])
            )
            int_offset += int_size
        list_chunks.append(resampler.convert(pcm[int_offset:]))
        assert b"".join(list_chunks) == whole

    def test_a_tone_keeps_its_pitch_and_level(self) -> None:
        list_out = _samples(PcmResampler(16000, 24000).convert(_tone(16000, 0.5)))
        # A 440 Hz tone at 24 kHz crosses zero about 880 times a second.
        int_crossings = sum(
            1
            for left, right in zip(list_out, list_out[1:])
            if (left < 0) != (right < 0)
        )
        assert 430 <= int_crossings <= 450
        assert 7500 <= max(list_out) <= 8000

    def test_a_reduction_damps_frequencies_the_new_rate_cannot_carry(self) -> None:
        # 10 kHz is above the 4 kHz limit of 8 kHz audio.
        list_out = _samples(PcmResampler(24000, 8000).convert(_tone(24000, 0.2, 10000)))
        assert max(abs(value) for value in list_out) < 8000 * 0.2

    def test_rates_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            PcmResampler(0, 16000)


class TestNativeSampleRate:
    @pytest.mark.parametrize(
        ("int_rate", "list_native", "int_expected"),
        [
            (16000, [8000, 16000, 24000], 16000),
            (16000, [24000], 24000),
            (8000, [16000, 24000], 16000),
            (24000, [16000], 16000),
            (16000, [], 16000),
        ],
    )
    def test_picks_the_nearest_rate_that_keeps_the_bandwidth(
        self, int_rate: int, list_native: list[int], int_expected: int
    ) -> None:
        assert native_sample_rate(int_rate, list_native) == int_expected
