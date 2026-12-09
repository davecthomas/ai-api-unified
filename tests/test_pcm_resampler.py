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
        # The filter's look-ahead (about 1.5 ms) waits for the next chunk.
        assert int_out - 40 <= int_out_samples <= int_out

    @pytest.mark.parametrize(
        ("int_in", "int_out"),
        [(16000, 24000), (24000, 16000), (24000, 8000), (8000, 24000)],
    )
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

    @pytest.mark.parametrize(("int_in", "int_out"), [(24000, 8000), (24000, 16000)])
    def test_chunks_shorter_than_one_step_keep_the_stride(
        self, int_in: int, int_out: int
    ) -> None:
        # Two-sample chunks at 24 -> 8 kHz are shorter than the three-sample
        # step between outputs; the skip must carry into the next chunk.
        pcm = _tone(int_in, 0.2)
        whole = PcmResampler(int_in, int_out).convert(pcm)
        resampler = PcmResampler(int_in, int_out)
        chunked = b"".join(
            resampler.convert(pcm[int_offset : int_offset + 4])
            for int_offset in range(0, len(pcm), 4)
        )
        assert chunked == whole

    def test_a_tone_keeps_its_pitch_and_level(self) -> None:
        list_out = _samples(PcmResampler(16000, 24000).convert(_tone(16000, 0.5)))
        # A 440 Hz tone at 24 kHz crosses zero about 880 times a second.
        int_crossings = sum(
            1
            for left, right in zip(list_out, list_out[1:])
            if (left < 0) != (right < 0)
        )
        assert 430 <= int_crossings <= 450
        assert 7800 <= max(list_out) <= 8100

    @pytest.mark.parametrize(
        ("int_in", "int_out", "float_hertz"),
        [
            (24000, 8000, 4500.0),
            (24000, 8000, 6000.0),
            (24000, 8000, 10000.0),
            (16000, 8000, 4500.0),
            (24000, 16000, 9000.0),
        ],
    )
    def test_a_reduction_removes_what_the_new_rate_cannot_carry(
        self, int_in: int, int_out: int, float_hertz: float
    ) -> None:
        # Each tone sits above the output's Nyquist limit and would fold back
        # into the voice band; it must come out below 1% of its level.
        list_out = _samples(
            PcmResampler(int_in, int_out).convert(_tone(int_in, 0.3, float_hertz))
        )
        assert max(abs(value) for value in list_out[50:-50]) < 8000 * 0.01

    @pytest.mark.parametrize(
        ("int_in", "int_out", "float_hertz"),
        [(24000, 8000, 1000.0), (24000, 8000, 3000.0), (24000, 16000, 6000.0)],
    )
    def test_a_reduction_keeps_the_voice_band(
        self, int_in: int, int_out: int, float_hertz: float
    ) -> None:
        list_out = _samples(
            PcmResampler(int_in, int_out).convert(_tone(int_in, 0.3, float_hertz))
        )
        assert 8000 * 0.95 <= max(abs(value) for value in list_out[50:-50]) <= 8100

    @pytest.mark.parametrize(
        ("int_in", "int_out"),
        [(16000, 24000), (24000, 16000), (24000, 8000), (8000, 24000)],
    )
    def test_flush_releases_the_held_tail(self, int_in: int, int_out: int) -> None:
        resampler = PcmResampler(int_in, int_out)
        # 100 ms in odd chunks; convert plus flush is exactly 100 ms out.
        pcm = _tone(int_in, 0.1)
        bytes_out = b"".join(
            resampler.convert(pcm[index : index + 302])
            for index in range(0, len(pcm), 302)
        )
        bytes_out += resampler.flush()
        assert len(bytes_out) // 2 == int_out // 10
        # The tail continues the tone; it is not a click to silence.
        assert abs(_samples(bytes_out)[-2]) > 0

    def test_flush_starts_a_new_stream(self) -> None:
        resampler = PcmResampler(24000, 16000)
        pcm = _tone(24000, 0.05)
        first = resampler.convert(pcm) + resampler.flush()
        assert resampler.convert(pcm) + resampler.flush() == first
        assert resampler.flush() == b""

    def test_reset_drops_held_audio(self) -> None:
        resampler = PcmResampler(24000, 16000)
        resampler.convert(_tone(24000, 0.05, 3000.0))
        resampler.reset()
        pcm = _tone(24000, 0.05)
        fresh = PcmResampler(24000, 16000)
        assert resampler.convert(pcm) == fresh.convert(pcm)

    def test_identity_holds_nothing(self) -> None:
        resampler = PcmResampler(16000, 16000)
        resampler.convert(_tone(16000, 0.01))
        assert resampler.flush() == b""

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
