# scripts/try_speech_to_speech.py
"""
Talk to a speech-to-speech model from the command line, end to end through
the library: AIFactory.get_ai_speech_to_speech_client, open_session,
send_audio, events, close.

Two modes:

- `--mic`: a live conversation through your microphone and speakers. Speak,
  pause, and the model answers. Ctrl+C ends it. Through speakers the model
  hears its own reply, takes it for an interruption, and answers its own
  words in a loop, so by default the microphone sends silence while the
  model talks and for half a second after. With headphones, pass
  `--allow-barge-in` to talk over the model and interrupt it.
- `--wav IN.wav`: stream a recorded question (16-bit mono PCM at 8, 16, or
  24 kHz) in real time, wait for the spoken answer, and save it to `--out`
  (default speech_to_speech_reply.wav); `--play` plays it afterward.

Either mode prints both sides' transcripts and the session's token usage and
cost. The engine and model come from `--engine` and `--model`, else from
the config (SPEECH_TO_SPEECH_ENGINE, SPEECH_TO_SPEECH_MODEL_NAME).
Credentials come from the environment or .env: AWS_PROFILE and AWS_REGION
for `nova-sonic` (Nova Sonic runs in us-east-1, us-west-2, eu-north-1, and
ap-northeast-1), OPENAI_API_KEY for `openai-realtime`. The microphone needs
the dev dependency sounddevice, and on macOS the terminal app needs
microphone permission (System Settings > Privacy & Security > Microphone).

    poetry run python scripts/try_speech_to_speech.py --mic
    poetry run python scripts/try_speech_to_speech.py --mic --voice tiffany
    poetry run python scripts/try_speech_to_speech.py --mic --engine openai-realtime
    poetry run python scripts/try_speech_to_speech.py --wav question.wav --play
    poetry run python scripts/try_speech_to_speech.py --list-voices

A minute of conversation costs about two cents on Nova Sonic.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import signal
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# 32 ms of audio per chunk, the pacing Nova Sonic is tuned for; OpenAI
# Realtime takes any chunk size.
CHUNK_SECONDS: float = 0.032
# Silence streamed after a recorded question so the model hears the pause.
WAV_TRAILING_SILENCE_SECONDS: float = 2.0
# Longest a --wav run waits for the answer after the question ends.
WAV_ANSWER_TIMEOUT_SECONDS: float = 30.0
# Unless --allow-barge-in, how long after playback the microphone stays
# muted, so the speakers' tail is not heard as the user. 0.3 s still let a
# laptop's speakers through in live tests.
MUTE_TAIL_SECONDS: float = 0.5
DIM: str = "\033[2m"
RESET: str = "\033[0m"


class PlaybackBuffer:
    """Thread-safe PCM queue the speaker callback drains."""

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._buffer: bytearray = bytearray()
        self.float_last_audio_monotonic: float = 0.0

    def write(self, pcm: bytes) -> None:
        with self._lock:
            self._buffer.extend(pcm)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()

    def read(self, int_byte_count: int) -> bytes:
        with self._lock:
            chunk: bytes = bytes(self._buffer[:int_byte_count])
            del self._buffer[:int_byte_count]
        if chunk:
            self.float_last_audio_monotonic = time.monotonic()
        # Normal return, padded with silence on underrun.
        return chunk + b"\x00" * (int_byte_count - len(chunk))

    @property
    def is_playing(self) -> bool:
        with self._lock:
            bool_buffered: bool = bool(self._buffer)
        return bool_buffered or (
            time.monotonic() - self.float_last_audio_monotonic < MUTE_TAIL_SECONDS
        )


def print_event(event: Any, state: dict[str, Any]) -> None:
    """Prints transcripts, interruptions, and tool calls as they arrive."""
    if event.type == "transcript":
        str_who: str = "you:  " if event.role == "user" else "model:"
        if event.final:
            str_gap: str = "\n" if event.role == "user" else ""
            print(f"{str_gap}{str_who} {event.text}")
        elif state.get("show_previews"):
            print(f"{DIM}{str_who} (preview) {event.text}{RESET}")
    elif event.type == "interrupted":
        print(f"{DIM}[interrupted]{RESET}")
    elif event.type == "tool_call":
        print(f"{DIM}[tool call {event.tool_call.name} {event.tool_call.input}]{RESET}")
    elif event.type == "usage":
        state["usage"] = event.usage


def print_summary(session: Any) -> None:
    """Prints the session's final usage and cost."""
    usage: Any = session.usage
    str_cost: str = (
        f"${usage.usd_cost:.4f}" if usage.usd_cost is not None else "unpriced"
    )
    print(
        f"\nsession {session.duration_seconds:.1f} s | speech tokens in "
        f"{usage.input_speech_tokens} out {usage.output_speech_tokens} | text "
        f"tokens in {usage.input_text_tokens} out {usage.output_text_tokens} | "
        f"cost {str_cost}"
    )


async def run_mic(client: Any, config: Any, args: argparse.Namespace) -> None:
    """A live conversation through the microphone and speakers."""
    import sounddevice

    from ai_api_unified.speech_to_speech import AISpeechToSpeechSessionClosedError

    int_in_rate: int = config.input_format.sample_rate_hertz
    int_out_rate: int = config.output_format.sample_rate_hertz
    int_in_frames: int = int(int_in_rate * CHUNK_SECONDS)
    playback: PlaybackBuffer = PlaybackBuffer()
    loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
    queue_mic: asyncio.Queue[bytes] = asyncio.Queue()
    state: dict[str, Any] = {"show_previews": args.show_previews}

    def on_mic(indata: Any, frames: int, time_info: Any, status: Any) -> None:
        loop.call_soon_threadsafe(queue_mic.put_nowait, bytes(indata))

    def on_speaker(outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        outdata[:] = playback.read(len(outdata))

    session: Any = None

    async def pump_mic() -> None:
        silence: bytes = b"\x00" * int_in_frames * 2
        while True:
            pcm: bytes = await queue_mic.get()
            if not args.allow_barge_in and playback.is_playing:
                pcm = silence
            await session.send_audio(pcm)

    async def read_events() -> None:
        async for event in session.events():
            if event.type == "audio":
                playback.write(event.audio)
                continue
            if event.type == "interrupted":
                playback.clear()
            print_event(event, state)

    # Open the microphone and speaker first: if the OS refuses them, no
    # session is left open holding one of the account's session slots.
    with (
        sounddevice.RawInputStream(
            samplerate=int_in_rate,
            channels=1,
            dtype="int16",
            blocksize=int_in_frames,
            callback=on_mic,
        ),
        sounddevice.RawOutputStream(
            samplerate=int_out_rate,
            channels=1,
            dtype="int16",
            blocksize=int(int_out_rate * CHUNK_SECONDS),
            callback=on_speaker,
        ),
    ):
        session = await client.open_session(config)
        # Drop what the microphone caught while the session was opening.
        while not queue_mic.empty():
            queue_mic.get_nowait()
        print(
            f"Talking to {client.model} as voice "
            f"{config.voice_id or client.capabilities.default_voice_id}. "
            f"Start speaking; Ctrl+C ends "
            f"(the model's limit is {client.capabilities.max_session_seconds} s)."
        )
        event_stop: asyncio.Event = asyncio.Event()
        loop.add_signal_handler(signal.SIGINT, event_stop.set)
        task_reader: asyncio.Task[None] = asyncio.create_task(read_events())
        task_mic: asyncio.Task[None] = asyncio.create_task(pump_mic())
        task_stop: asyncio.Task[bool] = asyncio.create_task(event_stop.wait())
        try:
            await asyncio.wait(
                {task_reader, task_mic, task_stop},
                timeout=args.seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            loop.remove_signal_handler(signal.SIGINT)
            task_mic.cancel()
            task_stop.cancel()
            await session.close()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(task_reader), timeout=10)
    print_summary(session)
    if task_reader.done() and not task_reader.cancelled() and task_reader.exception():
        # The provider's error, which explains a send that failed after it.
        raise task_reader.exception()  # type: ignore[misc]
    if task_mic.done() and not task_mic.cancelled() and task_mic.exception():
        exception_mic: BaseException | None = task_mic.exception()
        if not isinstance(exception_mic, AISpeechToSpeechSessionClosedError):
            raise exception_mic  # type: ignore[misc]


async def run_wav(client: Any, config: Any, args: argparse.Namespace) -> None:
    """Streams a recorded question and saves the spoken answer."""
    from ai_api_unified.speech_to_speech import AISpeechToSpeechSessionClosedError

    with wave.open(str(args.wav)) as wav_in:
        if wav_in.getsampwidth() != 2 or wav_in.getnchannels() != 1:
            raise SystemExit("--wav needs 16-bit mono PCM.")
        pcm_question: bytes = wav_in.readframes(wav_in.getnframes())
        int_in_rate: int = wav_in.getframerate()
    config = config.model_copy(
        update={
            "input_format": config.input_format.model_copy(
                update={"sample_rate_hertz": int_in_rate}
            )
        }
    )
    session: Any = await client.open_session(config)
    reply: bytearray = bytearray()
    state: dict[str, Any] = {"show_previews": args.show_previews}
    event_turn_end: asyncio.Event = asyncio.Event()

    async def read_events() -> None:
        async for event in session.events():
            if event.type == "audio":
                reply.extend(event.audio)
                continue
            print_event(event, state)
            if event.type == "turn_end":
                event_turn_end.set()

    task_reader: asyncio.Task[None] = asyncio.create_task(read_events())
    int_chunk: int = int(int_in_rate * CHUNK_SECONDS) * 2
    try:
        for int_offset in range(0, len(pcm_question), int_chunk):
            await session.send_audio(pcm_question[int_offset : int_offset + int_chunk])
            await asyncio.sleep(CHUNK_SECONDS)
        # The model's clock runs on input audio, so silence keeps it running:
        # first until the answer's audio has all arrived, then for as long as
        # the answer takes to play, so the final transcript of it arrives.
        silence: bytes = b"\x00" * int_chunk
        float_deadline: float = time.monotonic() + WAV_ANSWER_TIMEOUT_SECONDS
        while time.monotonic() < float_deadline and not event_turn_end.is_set():
            await session.send_audio(silence)
            await asyncio.sleep(CHUNK_SECONDS)
        float_play_seconds: float = len(reply) / config.output_format.bytes_per_second
        float_until: float = min(
            float_deadline,
            time.monotonic() + float_play_seconds + WAV_TRAILING_SILENCE_SECONDS,
        )
        while time.monotonic() < float_until:
            await session.send_audio(silence)
            await asyncio.sleep(CHUNK_SECONDS)
    except AISpeechToSpeechSessionClosedError:
        # The provider ended the session; the reader holds the reason.
        pass
    finally:
        await session.close()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(task_reader), timeout=10)
    if task_reader.done() and not task_reader.cancelled() and task_reader.exception():
        raise task_reader.exception()  # type: ignore[misc]
    path_out: Path = Path(args.out)
    with wave.open(str(path_out), "wb") as wav_out:
        wav_out.setnchannels(1)
        wav_out.setsampwidth(2)
        wav_out.setframerate(config.output_format.sample_rate_hertz)
        wav_out.writeframes(bytes(reply))
    print(
        f"\nreply audio: {path_out} ({len(reply) / config.output_format.bytes_per_second:.1f} s)"
    )
    print_summary(session)
    if args.play and reply:
        subprocess.run(["afplay", str(path_out)], check=False)


def build_parser() -> argparse.ArgumentParser:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Talk to a speech-to-speech model through ai-api-unified."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mic", action="store_true", help="live conversation")
    mode.add_argument("--wav", type=Path, help="stream a recorded question")
    mode.add_argument("--list-voices", action="store_true", help="print the voices")
    parser.add_argument("--model", help="model id, e.g. amazon.nova-2-sonic-v1:0")
    parser.add_argument("--engine", help="engine token; default from config")
    parser.add_argument("--voice", help="voice id; default the model's")
    parser.add_argument(
        "--system-prompt",
        default="You are a friendly voice assistant. Keep answers short and conversational.",
    )
    parser.add_argument(
        "--sensitivity",
        choices=["high", "medium", "low"],
        help="turn detection: high answers after short pauses, low waits longer",
    )
    parser.add_argument("--seconds", type=float, default=300.0, help="mic mode limit")
    parser.add_argument(
        "--allow-barge-in",
        action="store_true",
        help="keep the mic live while the model talks; use headphones",
    )
    parser.add_argument("--show-previews", action="store_true")
    parser.add_argument("--out", default="speech_to_speech_reply.wav")
    parser.add_argument("--play", action="store_true", help="play the --wav reply")
    return parser


def engine_default_model(str_engine: str) -> str | None:
    """
    The default model of an engine named with --engine. A model in the
    config belongs to the configured engine, so it is not used for another.
    """
    if str_engine == "openai-realtime":
        from ai_api_unified.speech_to_speech.ai_openai_speech_to_speech import (
            DEFAULT_OPENAI_REALTIME_MODEL,
        )

        # Early return with OpenAI's default.
        return DEFAULT_OPENAI_REALTIME_MODEL
    if str_engine == "nova-sonic":
        from ai_api_unified.speech_to_speech.ai_bedrock_speech_to_speech import (
            DEFAULT_NOVA_SONIC_MODEL,
        )

        # Early return with Nova Sonic's default.
        return DEFAULT_NOVA_SONIC_MODEL
    # Normal return: unknown here; the factory reports the engine.
    return None


async def main(list_args: list[str]) -> int:
    args: argparse.Namespace = build_parser().parse_args(list_args)
    load_dotenv()
    from ai_api_unified import AIFactory
    from ai_api_unified.speech_to_speech import AISpeechSessionConfig

    str_model: str | None = args.model
    if args.engine and not str_model:
        str_model = engine_default_model(args.engine)
    client: Any = AIFactory.get_ai_speech_to_speech_client(
        model_name=str_model, speech_to_speech_engine=args.engine
    )
    if args.list_voices:
        for voice in client.list_voices():
            str_extra: str = " (polyglot)" if voice.polyglot else ""
            print(
                f"{voice.voice_id:10} {voice.locale:6} {voice.gender or '':7}{str_extra}"
            )
        return 0
    config: Any = AISpeechSessionConfig(
        system_prompt=args.system_prompt,
        voice_id=args.voice,
        turn_detection_sensitivity=args.sensitivity,
    )
    if args.mic:
        await run_mic(client, config, args)
    else:
        await run_wav(client, config, args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(sys.argv[1:])))
    except KeyboardInterrupt:
        print("\nended")
