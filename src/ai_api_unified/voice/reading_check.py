"""
Compares what a speech model says it read with the text it was given.

A conversation model asked to read aloud can skip, change, answer, or add to
the text. Its transcript nearly always repeats the text as written, so any
difference is suspect, except the ways a person would read the same text: "St."
as "Street", "$5" as "five dollars", "#" as "number".
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum

# The models speak 9 to 18 letters per second of sound. Above this, some of
# the text was not spoken.
MAX_LETTERS_PER_SECOND: float = 22.0
# One Chinese or Japanese character or Korean syllable takes about as long to
# say as this many letters.
EAST_ASIAN_LETTER_WEIGHT: float = 2.5
# More than this is a wrong reading, however often the model repeats it.
MAX_MISSING_SHARE: float = 0.1
MAX_MISSING_RUN: int = 3
MAX_ADDED_WORDS: int = 3
# Words a reader may use for what is not written as a word: "#" as "number",
# "°C" as "degrees Celsius", "e.g." as "for example".
WORDS_PER_SYMBOL: int = 3
WORDS_PER_ABBREVIATION: int = 3
# At least this alike, two words may be spellings of one ("OK" and "okay").
MIN_ALIKE_RATIO: float = 0.6

_EAST_ASIAN: str = "぀-ヿ㐀-䶿一-鿿가-힯"
# Chinese and Japanese number characters, which a transcript may write as digits.
_EAST_ASIAN_NUMBERS: str = "〇零一二三四五六七八九十百千万萬億亿"
# In order: a markup tag, a number, an East Asian character, a word, a symbol.
_RE_TOKEN: re.Pattern[str] = re.compile(
    r"(?P<tag></?[a-z][^<>]*>)"
    r"|(?P<number>\d+(?:,\d{3})+(?!\d)|\d+)"
    rf"|(?P<east_asian>[{_EAST_ASIAN}〇])"
    rf"|(?P<word>[^\W\d_{_EAST_ASIAN}]+)"
    r"|(?P<symbol>[^\w\s]|_)"
)
_RE_EAST_ASIAN: re.Pattern[str] = re.compile(rf"[{_EAST_ASIAN}〇]")
# Punctuation that is heard only as a pause.
_PAUSES: frozenset[str] = frozenset("\"'“”‘’«»()[]{},;:.!?¡¿…—–-。、！？，；：「」")
# Abbreviations that can end a sentence or stand before a name. Others are
# known by the lower-case word or the number after them ("approx. three").
_ABBREVIATIONS: frozenset[str] = frozenset(
    "dr mr mrs ms prof st ave blvd rd hwy vs etc jr sr inc ltd co corp dept "
    "approx mt ft lb lbs oz kg km cm mm mi tbsp tsp hr hrs jan feb apr aug sept "
    "oct nov dec gov sen capt lt sgt phd str usw bzw".split()
)
_NUMBER_WORDS: dict[str, int] = {
    word: value
    for value, str_words in enumerate(
        (
            "zero oh,one first,two second,three third,four fourth,five fifth,"
            "six sixth,seven seventh,eight eighth,nine ninth,ten tenth,"
            "eleven eleventh,twelve twelfth,thirteen thirteenth,"
            "fourteen fourteenth,fifteen fifteenth,sixteen sixteenth,"
            "seventeen seventeenth,eighteen eighteenth,nineteen nineteenth"
        ).split(",")
    )
    for word in str_words.split()
} | {
    word: 20 + 10 * index
    for index, str_words in enumerate(
        (
            "twenty twentieth,thirty thirtieth,forty fortieth,fifty fiftieth,"
            "sixty sixtieth,seventy seventieth,eighty eightieth,ninety ninetieth"
        ).split(",")
    )
    for word in str_words.split()
}
_SCALE_WORDS: dict[str, int] = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}
# "$5M" may be read as "five million dollars".
_SCALE_LETTERS: frozenset[str] = frozenset({"k", "m", "b", "bn", "mm"})


class _Kind(Enum):
    """How closely a token must be repeated."""

    WORD = "word"
    NUMBER = "number"
    # Read out in words of the reader's choosing, but not left out.
    FREE = "free"
    # May also be left out: a symbol or a markup tag.
    SILENT = "silent"


@dataclass(frozen=True)
class _Token:
    """One word, number, or symbol of the text."""

    text: str
    kind: _Kind


@dataclass(frozen=True)
class Misreading:
    """
    How a reading differs from the text.

    Attributes:
        reason: The difference, in counts; never the text itself.
        is_wrong: The reading must not be used. Otherwise the difference is
            small, and may be how the model reads this text.
    """

    reason: str
    is_wrong: bool


def _fold(str_text: str) -> str:
    """Lower case, without accents or apostrophes, in one spelling."""
    str_marked: str = unicodedata.normalize("NFKD", str_text.casefold())
    str_plain: str = "".join(
        char
        for char in re.sub(r"['’]", "", str_marked)
        if not unicodedata.category(char).startswith("M")
    )
    # Normal return; NFC puts Korean syllables back together.
    return unicodedata.normalize("NFC", str_plain)


def _is_symbol(*tuple_chars: str) -> bool:
    """Whether any of the characters is one a reader says in words."""
    # Normal return; a pause mark or a space is not one.
    return any(
        char.strip() and not char.isalnum() and char not in _PAUSES and char != "\x00"
        for char in tuple_chars
    )


def _is_abbreviation(str_folded: str, match: re.Match[str]) -> bool:
    """Whether the word at `match` is an abbreviation a reader may expand."""
    if not str_folded.startswith(".", match.end()):
        # Early return: no full stop after it.
        return False
    if match.start() and str_folded[match.start() - 1] == ".":
        # Early return: the "g" of "e.g."
        return True
    str_after: str = str_folded[match.end() + 1 :]
    # Normal return: the "e" of "e.g.", a known one, or one the sentence goes
    # on after. Folding hides capitals, so that last case is in `_tokens`.
    return str_after[:1].isalpha() or match.group() in _ABBREVIATIONS


def _tokens(str_text: str) -> list[_Token]:
    """The text's words, numbers, and symbols, with how each must be read."""
    list_tokens: list[_Token] = []
    # A full stop before a lower-case word or a number does not end a sentence.
    str_marked: str = re.sub(
        r"(?<=[^\W\d_])\.(?=[,;]?\s+(?P<next>\S))",
        lambda match: (
            "\x00"
            if match.group("next").islower() or match.group("next").isdigit()
            else "."
        ),
        str_text,
    )
    str_folded: str = _fold(str_marked)
    # Loop over the tokens, leaving out punctuation heard as a pause.
    for match in _RE_TOKEN.finditer(str_folded):
        str_token: str = match.group()
        str_before: str = str_folded[match.start() - 1 : match.start()]
        str_after: str = str_folded[match.end() : match.end() + 1]
        kind: _Kind = _Kind.WORD
        if match.lastgroup == "tag":
            kind = _Kind.SILENT
        elif match.lastgroup == "number":
            str_token, kind = str_token.replace(",", ""), _Kind.NUMBER
        elif match.lastgroup == "east_asian":
            if str_token in _EAST_ASIAN_NUMBERS:
                kind = _Kind.FREE
        elif match.lastgroup == "symbol":
            # A pause mark is read out in "5:45", "a.b", and "-4".
            bool_read: bool = bool(str_before.strip() and str_after.strip()) or (
                str_token in "-–" and str_after.isdigit()
            )
            if str_token == "\x00" or (str_token in _PAUSES and not bool_read):
                continue
            kind = _Kind.SILENT
        elif (
            str_before.isdigit()
            or str_after.isdigit()
            or str_after == "\x00"
            or (len(str_token) <= 2 and _is_symbol(str_before, str_after))
            or _is_abbreviation(str_folded, match)
        ):
            # A unit or a code ("5kg", "B12", "°C", "w/") or an abbreviation.
            kind = _Kind.FREE
        list_tokens.append(_Token(str_token, kind))
    # Normal return with the tokens, in order.
    return list_tokens


def _numbers_in(list_words: list[str]) -> list[str]:
    """The numbers among the words, as digits: "nineteen ten" is 19 and 10."""
    list_numbers: list[str] = []
    int_total: int = 0
    int_part: int | None = None

    def _end() -> None:
        nonlocal int_total, int_part
        if int_part is not None or int_total:
            list_numbers.append(str(int_total + (int_part or 0)))
        int_total, int_part = 0, None

    # Loop over the words, building up one spelled-out number at a time.
    for str_word in list_words:
        int_value: int | None = _NUMBER_WORDS.get(str_word)
        if int_value is not None:
            # "twenty" takes "six"; "two hundred" takes "fifty" or "six".
            int_room: int = 0
            if int_part:
                int_room = (
                    100 if int_part % 100 == 0 else 10 if int_part % 10 == 0 else 0
                )
                if int_part < 20:
                    int_room = 0
            if int_part is not None and not 0 < int_value < int_room:
                _end()
            int_part = (int_part or 0) + int_value
        elif str_word == "hundred":
            int_part = (int_part or 1) * 100
        elif str_word in _SCALE_WORDS:
            int_total += (int_part or 1) * _SCALE_WORDS[str_word]
            int_part = None
        elif str_word != "and":
            _end()
            if str_word.isdigit():
                list_numbers.append(str_word)
    _end()
    # Normal return with the numbers, in order.
    return list_numbers


def _numbers_agree(
    list_text: list[str], list_said: list[str], *, bool_scaled: bool
) -> bool:
    """
    Whether the numbers said can be the numbers written. They may be grouped
    another way ("2026" as "twenty twenty-six"), and up to half may have been
    said as words ("11/30" as "November 30").
    """
    str_said: str = "".join(list_said)
    if not str_said:
        # Early return: said in words this module does not know.
        return True
    if bool_scaled:
        # Early return for "$5M": the zeros of "five million" are not written.
        return str_said.rstrip("0") == "".join(list_text).rstrip("0")
    int_left_out: int = 0
    # Loop over the written numbers, taking each off the front of those said.
    for str_number in list_text:
        str_short: str = str_number.lstrip("0") or "0"
        if str_said.startswith(str_number):
            str_said = str_said[len(str_number) :]
        elif str_said.startswith(str_short):
            str_said = str_said[len(str_short) :]
        else:
            int_left_out += 1
    # Normal return: nothing else was said, and enough of them were.
    return not str_said and int_left_out * 2 <= len(list_text)


def _are_alike(list_text: list[str], list_said: list[str]) -> bool:
    """Whether the words said may be the words written, spelled another way."""
    str_text: str = "".join(list_text)
    str_said: str = "".join(list_said)
    # Normal return: the same number, or most letters in common.
    return bool(str_text and str_said) and (
        _numbers_in(list_text) == _numbers_in(list_said) != []
        or SequenceMatcher(None, str_text, str_said, autojunk=False).ratio()
        >= MIN_ALIKE_RATIO
    )


def spoken_words(str_transcript: str) -> list[str]:
    """The words and numbers of a transcript, to tell if two readings match."""
    # Normal return without the symbols.
    return [
        token.text
        for token in _tokens(str_transcript)
        if token.kind is not _Kind.SILENT
    ]


def check_reading(
    str_text: str, str_transcript: str, float_seconds: float
) -> Misreading | None:
    """
    Compares a reading with its text.

    Args:
        str_text: What was to be read.
        str_transcript: What the model reports it said.
        float_seconds: Seconds of sound in the audio, at normal speed.

    Returns:
        The difference, or None when the text was read as written.
    """
    list_text: list[_Token] = _tokens(str_text)
    int_expected: int = sum(
        token.kind in (_Kind.WORD, _Kind.NUMBER) for token in list_text
    )
    float_letters: float = sum(
        (
            EAST_ASIAN_LETTER_WEIGHT
            if _RE_EAST_ASIAN.match(token.text)
            else len(token.text)
        )
        for token in list_text
        if token.kind is not _Kind.SILENT
    )
    if not float_letters:
        # Early return: nothing to say, such as a lone emoji.
        return None
    if float_seconds * MAX_LETTERS_PER_SECOND < float_letters:
        # Early return: the audio is silent or stops before the text does.
        return Misreading(
            f"{float_seconds:.1f} seconds of sound for {float_letters:.0f} letters",
            is_wrong=True,
        )
    list_said: list[_Token] = _tokens(str_transcript)
    int_missing: int = 0
    int_longest_run: int = 0
    int_changed: int = 0
    int_added: int = 0
    # Loop over the differences between the text and the transcript.
    for str_op, int_a, int_b, int_c, int_d in SequenceMatcher(
        None,
        [token.text for token in list_text],
        [token.text for token in list_said],
        autojunk=False,
    ).get_opcodes():
        if str_op == "equal":
            continue
        list_gap: list[_Token] = list_text[int_a:int_b]
        list_spoken: list[str] = [
            token.text
            for token in list_said[int_c:int_d]
            if token.kind is not _Kind.SILENT
        ]
        list_words: list[str] = [t.text for t in list_gap if t.kind is _Kind.WORD]
        list_numbers: list[str] = [t.text for t in list_gap if t.kind is _Kind.NUMBER]
        list_free: list[str] = [t.text for t in list_gap if t.kind is _Kind.FREE]
        int_run: int = 0
        if list_words and _are_alike(list_words, list_spoken):
            int_changed += len(list_words)
        else:
            int_run += len(list_words)
        if list_numbers and not (
            list_spoken
            and _numbers_agree(
                list_numbers,
                _numbers_in(list_spoken),
                bool_scaled=not _SCALE_LETTERS.isdisjoint(list_free),
            )
        ):
            int_run += len(list_numbers)
        if list_free and not list_spoken:
            int_run += 1
        int_missing += int_run
        int_longest_run = max(int_longest_run, int_run)
        # What a reader may say for the rest; two words for each digit.
        int_may_say: int = (
            len(list_words)
            + sum(2 + 2 * len(str_number) for str_number in list_numbers)
            + WORDS_PER_ABBREVIATION * len(list_free)
            + WORDS_PER_SYMBOL * sum(t.kind is _Kind.SILENT for t in list_gap)
        )
        int_added += max(0, len(list_spoken) - int_may_say)
    if not (int_missing or int_changed or int_added):
        # Early return: read as written.
        return None
    # Normal return with the difference, in counts.
    return Misreading(
        f"of {int_expected} words, {int_missing} missing, {int_changed} changed, "
        f"{int_added} added",
        is_wrong=(
            int_missing > max(1, int(int_expected * MAX_MISSING_SHARE))
            or int_longest_run > MAX_MISSING_RUN
            or 0 < int_expected <= int_missing
            or int_added > min(MAX_ADDED_WORDS, 1 + int_expected // 10)
        ),
    )
