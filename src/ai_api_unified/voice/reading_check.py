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
from decimal import Decimal
from difflib import SequenceMatcher
from enum import Enum

# The models speak 9 to 18 letters per second of sound. Above this, some of
# the text was not spoken.
MAX_LETTERS_PER_SECOND: float = 22.0
# One Chinese or Japanese character or Korean syllable takes about as long to
# say as this many letters.
EAST_ASIAN_LETTER_WEIGHT: float = 2.5
# Sound far beyond the text is not a reading of it: asked for one emoji, a model
# once made 141 seconds of sound. Both are generous, for slow deliveries.
MAX_SECONDS_PER_CHARACTER: float = 0.5
SPARE_SECONDS: float = 10.0
# More differences than this make a wrong reading, however often the model
# repeats it.
MAX_DIFFERENT_SHARE: float = 0.1
MAX_DIFFERENT_RUN: int = 3
MAX_ADDED_WORDS: int = 3
# Words a reader may use for an abbreviation: "e.g." as "for example".
WORDS_PER_ABBREVIATION: int = 3
# At least this alike, two words may be spellings of one ("OK" and "okay").
MIN_ALIKE_RATIO: float = 0.6

_EAST_ASIAN: str = "぀-ヿ㐀-䶿一-鿿가-힯"
# Chinese and Japanese number characters, which a transcript may write as digits.
_EAST_ASIAN_DIGITS: dict[str, int] = {
    char: value for value, char in enumerate("零一二三四五六七八九")
} | {"〇": 0}
_EAST_ASIAN_UNITS: dict[str, int] = {"十": 10, "百": 100, "千": 1_000}
_EAST_ASIAN_SCALES: dict[str, int] = {
    "万": 10_000,
    "萬": 10_000,
    "億": 100_000_000,
    "亿": 100_000_000,
}
_EAST_ASIAN_NUMBERS: str = "".join(
    _EAST_ASIAN_DIGITS | _EAST_ASIAN_UNITS | _EAST_ASIAN_SCALES
)
# In order: a markup tag, a number, an East Asian number, an East Asian
# character, a word, a symbol.
_RE_TOKEN: re.Pattern[str] = re.compile(
    r"(?P<tag></?[a-z][^<>]*>)"
    r"|(?P<number>\d+(?:,\d{3})+(?!\d)|\d+)"
    rf"|(?P<east_asian_number>[{_EAST_ASIAN_NUMBERS}]+)"
    rf"|(?P<east_asian>[{_EAST_ASIAN}])"
    rf"|(?P<word>[^\W\d_{_EAST_ASIAN}]+)"
    r"|(?P<symbol>[^\w\s]|_)"
)
_RE_EAST_ASIAN: re.Pattern[str] = re.compile(rf"[{_EAST_ASIAN}]")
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
# "10 ** 2" as "ten squared".
_NUMBER_WORDS |= {"squared": 2, "cubed": 3}
# "3/4" as "three quarters".
_FRACTION_WORDS: dict[str, str] = {"half": "2", "quarter": "4", "quarters": "4"}
_SCALE_WORDS: dict[str, int] = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
# "$5M" as "five million dollars".
_SCALE_LETTERS: dict[str, int] = {
    "k": 1_000,
    "m": 1_000_000,
    "mm": 1_000_000,
    "b": 1_000_000_000,
    "bn": 1_000_000_000,
    "t": 1_000_000_000_000,
    "tn": 1_000_000_000_000,
}
# "11/30" as "November 30".
_MONTHS: dict[str, str] = {
    month: str(value)
    for value, month in enumerate(
        (
            "january february march april may june july august september "
            "october november december"
        ).split(),
        start=1,
    )
}
_NUMERIC_WORDS: frozenset[str] = (
    frozenset(_NUMBER_WORDS)
    | frozenset(_FRACTION_WORDS)
    | frozenset(_SCALE_WORDS)
    | {"hundred"}
)
# Symbols that change an amount, so one left out is a missing word. A minus sign
# before a number is another.
_AMOUNT_SYMBOLS: frozenset[str] = frozenset("$€£¥%")
# The "nd" of "2nd".
_ORDINAL_ENDINGS: frozenset[str] = frozenset({"st", "nd", "rd", "th"})
# What a reader says for a symbol, besides its Unicode name: "#" is NUMBER SIGN.
# The percent words are also Spanish, French, Italian, Portuguese, and German.
_SYMBOL_WORDS: frozenset[str] = frozenset(
    "a about and approximately at by cento ciento close colon cent dash degree dollar dot "
    "ellipsis emoji equal euro hash hashtag hyphen minus mark negative number "
    "oclock of open over paren per percent por pour prozent plus point pound question quote slash "
    "star then through times to trademark underscore unquote".split()
)


class _Kind(Enum):
    """How closely a token must be repeated."""

    WORD = "word"
    NUMBER = "number"
    # An abbreviation or a unit, which may be said in full but not left out.
    FREE = "free"
    # A symbol that changes an amount, said by its name.
    SIGN = "sign"
    # Any other symbol or a markup tag, which may also be left out.
    SILENT = "silent"


_SYMBOL_KINDS: frozenset[_Kind] = frozenset({_Kind.SIGN, _Kind.SILENT})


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
        for char in re.sub(r"['’]", "", str_marked).replace("−", "-")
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


def _east_asian_number(str_number: str) -> str:
    """The number as digits: "二十五" is 25 and "二〇二六" is 2026."""
    int_total: int = 0
    int_section: int = 0
    int_digits: int = 0
    # Loop over the characters; a unit takes the digits before it.
    for char in str_number:
        if char in _EAST_ASIAN_DIGITS:
            int_digits = int_digits * 10 + _EAST_ASIAN_DIGITS[char]
        elif char in _EAST_ASIAN_UNITS:
            int_section += (int_digits or 1) * _EAST_ASIAN_UNITS[char]
            int_digits = 0
        else:
            int_total += (int_section + int_digits or 1) * _EAST_ASIAN_SCALES[char]
            int_section = int_digits = 0
    # Normal return with the value.
    return str(int_total + int_section + int_digits)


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
            if str_token == "00" and str_before in (":", "."):
                # "9:00" may be read as "nine".
                kind = _Kind.SILENT
        elif match.lastgroup == "east_asian_number":
            str_token, kind = _east_asian_number(str_token), _Kind.NUMBER
        elif match.lastgroup == "east_asian":
            kind = _Kind.WORD
        elif match.lastgroup == "symbol":
            # A pause mark is read out in "5:45", "a.b", and "-4".
            bool_read: bool = bool(str_before.strip() and str_after.strip()) or (
                str_token in "-–" and str_after.isdigit()
            )
            if str_token == "\x00" or (str_token in _PAUSES and not bool_read):
                continue
            bool_minus: bool = (
                str_token == "-" and str_after.isdigit() and not str_before.isalnum()
            )
            kind = (
                _Kind.SIGN
                if bool_minus or str_token in _AMOUNT_SYMBOLS
                else _Kind.SILENT
            )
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

    str_previous: str = ""
    # Loop over the words, building up one spelled-out number at a time.
    for str_word in list_words:
        bool_follows_number: bool = str_previous in _NUMERIC_WORDS or (
            str_previous.isdigit()
        )
        str_previous = str_word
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
        elif str_word in _FRACTION_WORDS:
            _end()
            if not bool_follows_number:
                # "a half" is 1/2; "three quarters" already has its 3.
                list_numbers.append("1")
            list_numbers.append(_FRACTION_WORDS[str_word])
        elif str_word != "and":
            _end()
            if str_word.isdigit():
                list_numbers.append(str_word)
    _end()
    # Normal return with the numbers, in order.
    return list_numbers


def _amounts_in(list_words: list[str]) -> list[Decimal]:
    """
    The numbers among the words as values, with their scales: "5.6M" and "five
    point six million" are both 5,600,000.
    """
    list_amounts: list[Decimal] = []
    total: Decimal = Decimal(0)
    list_part: list[str] = []
    int_last_scale: int = 0

    def _end() -> None:
        nonlocal total, int_last_scale
        if total or list_part:
            list_amounts.append(total + _value())
        total, int_last_scale = Decimal(0), 0

    def _value() -> Decimal:
        int_point: int = next(
            (i for i, word in enumerate(list_part) if word in (".", "point")),
            len(list_part),
        )
        str_whole: str = "".join(_numbers_in(list_part[:int_point])) or "0"
        str_decimals: str = "".join(_numbers_in(list_part[int_point + 1 :])) or "0"
        list_part.clear()
        # Normal return with the digits read so far.
        return Decimal(f"{str_whole}.{str_decimals}")

    # Loop over the words; a scale takes the number before it.
    for str_word in list_words:
        int_scale: int | None = _SCALE_WORDS.get(str_word) or _SCALE_LETTERS.get(
            str_word
        )
        if int_scale is not None:
            value: Decimal = _value() if list_part else Decimal(1)
            if int_scale >= int_last_scale > 0:
                # "five million six million" is two amounts.
                _end()
            total += value * int_scale
            int_last_scale = int_scale
        elif (
            str_word.isdigit()
            or str_word in _NUMERIC_WORDS
            or str_word in (".", "point")
        ):
            list_part.append(str_word)
        elif str_word != "and":
            _end()
    _end()
    # Normal return with the values, in order.
    return list_amounts


def _numbers_agree(
    list_text: list[str], list_spoken: list[str], *, bool_decimal: bool
) -> bool:
    """
    Whether the numbers spoken are the numbers written. They may be grouped
    another way: "2026" as "twenty twenty-six". With `bool_decimal` there is a
    decimal point between them, so "12.50" is not "1250".
    """
    bool_date: bool = not _MONTHS.keys().isdisjoint(list_spoken)
    if bool_date:
        # A date's parts may change places, so the longest is looked for first.
        list_spoken = [_MONTHS.get(str_word, str_word) for str_word in list_spoken]
        list_text = sorted(list_text, key=len, reverse=True)
    list_said: list[str] = _numbers_in(list_spoken)
    if bool_decimal and max(map(len, list_said), default=0) > max(map(len, list_text)):
        # Early return: two written numbers were said as one.
        return False
    str_said: str = "".join(list_said)
    # Loop over the written numbers, taking each out of those said.
    for str_number in list_text:
        str_short: str = str_number.lstrip("0") or "0"
        for str_form in (str_number, str_short):
            int_at: int = str_said.find(str_form)
            if int_at == 0 or (bool_date and int_at > 0):
                str_said = str_said[:int_at] + str_said[int_at + len(str_form) :]
                break
        else:
            # Early return: this number was not said.
            return False
    # Normal return: no other number was said.
    return not str_said


def _symbol_words(list_symbols: list[str]) -> set[str]:
    """What a reader may say for the symbols: "party popper" for an emoji."""
    set_words: set[str] = set(_SYMBOL_WORDS)
    # Loop over the symbols, adding the words of their names.
    for str_symbol in list_symbols:
        set_words.update(re.findall(r"[^\W\d_]+", str_symbol))
        for char in str_symbol:
            set_words.update(re.findall("[a-z]+", unicodedata.name(char, "").lower()))
    # Normal return with the words, in the singular and the plural.
    return set_words | {f"{str_word}s" for str_word in set_words}


def _are_alike(list_text: list[str], list_said: list[str]) -> bool:
    """Whether the words said may be the words written, spelled another way."""
    # Normal return: most letters in common.
    return (
        SequenceMatcher(
            None, "".join(list_text), "".join(list_said), autojunk=False
        ).ratio()
        >= MIN_ALIKE_RATIO
    )


def _compare(list_text: list[_Token], list_said: list[_Token]) -> tuple[int, int, int]:
    """
    Compares a stretch of the text with what was said in its place.

    Args:
        list_text: The text's tokens; may be empty.
        list_said: The transcript's tokens there; may be empty.

    Returns:
        How many words are missing, changed, and added. Words a person might
        have read out for the same text count as none.
    """
    list_spoken: list[str] = [t.text for t in list_said if t.kind not in _SYMBOL_KINDS]
    list_symbols: list[str] = [t.text for t in list_text if t.kind in _SYMBOL_KINDS]
    list_free: list[str] = [t.text for t in list_text if t.kind is _Kind.FREE]
    list_numeric: list[str] = [
        t.text
        for t in list_text
        if t.kind is _Kind.NUMBER or (t.kind is _Kind.WORD and t.text in _NUMERIC_WORDS)
    ]
    list_words: list[str] = [
        t.text
        for t in list_text
        if t.kind is _Kind.WORD and t.text not in _NUMERIC_WORDS
    ]
    set_explained: set[str] = _symbol_words(list_symbols) if list_symbols else set()
    set_names: set[str] = set_explained - _NUMERIC_WORDS - {"and", "point"}
    if list_numeric or not _SCALE_LETTERS.keys().isdisjoint(list_free):
        set_explained |= _NUMERIC_WORDS | {"and", "point"}
    if list_numeric:
        set_explained |= _MONTHS.keys()
    # What was said that is no number or symbol of this stretch.
    list_other: list[str] = [
        str_word
        for str_word in list_spoken
        if str_word not in set_explained and not (list_numeric and str_word.isdigit())
    ]
    int_missing: int = 0
    int_changed: int = 0
    int_may_say: int = len(list_words) + WORDS_PER_ABBREVIATION * len(list_free)

    list_amounts: list[Decimal] = _amounts_in([t.text for t in list_text])
    if not _SCALE_LETTERS.keys().isdisjoint(list_free) and list_amounts == _amounts_in(
        [t.text for t in list_said]
    ):
        # "$5M" was read as "five million dollars".
        list_free = [
            str_free for str_free in list_free if str_free not in _SCALE_LETTERS
        ]
    elif list_numeric and not _numbers_agree(
        _numbers_in(list_numeric),
        list_spoken,
        # "1.500" is a thousand and a half in some languages.
        bool_decimal=not {".", ","}.isdisjoint(list_symbols)
        and len(list_numeric[-1]) != 3,
    ):
        if list_other and not _numbers_in(list_spoken):
            # Perhaps said in another language's words; one difference.
            int_missing += 1
            int_may_say += sum(2 + 2 * len(str_number) for str_number in list_numeric)
        else:
            int_missing += len(list_numeric)

    if list_words and "".join(list_words) != "".join(list_other):
        if list_other and _are_alike(list_words, list_other):
            int_changed += len(list_words)
        else:
            int_missing += len(list_words)

    if list_numeric:
        list_free = [
            str_free for str_free in list_free if str_free not in _ORDINAL_ENDINGS
        ]
    if list_free and not list_other:
        int_missing += 1
    elif list_free and not list_words:
        # "Dr." may be "doctor" or "drive", but not "nurse".
        set_initials: set[str] = {str_word[0] for str_word in list_other}
        if set_initials.isdisjoint(str_free[0] for str_free in list_free):
            int_changed += 1

    if (
        any(t.kind is _Kind.SIGN for t in list_text)
        and not list_other
        and set_names.isdisjoint(list_spoken)
    ):
        # "-4" was read as "four".
        int_missing += 1

    # Normal return with the counts.
    return int_missing, int_changed, max(0, len(list_other) - int_may_say)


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
    list_said: list[_Token] = _tokens(str_transcript)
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
        if token.kind not in _SYMBOL_KINDS
    )
    if (
        float_seconds * MAX_LETTERS_PER_SECOND < float_letters
        or float_seconds > SPARE_SECONDS + MAX_SECONDS_PER_CHARACTER * len(str_text)
    ):
        # Early return: the audio is silent, stops before the text does, or
        # goes on long after it.
        return Misreading(
            f"{float_seconds:.1f} seconds of sound for {float_letters:.0f} letters",
            is_wrong=True,
        )
    if not float_letters:
        # A text of symbols may be read as their names or not at all.
        set_names: set[str] = _symbol_words(str_text.split())
        int_other: int = sum(
            token.text not in set_names
            for token in list_said
            if token.kind not in _SYMBOL_KINDS
        )
        # Early return: nothing else was to be said.
        return (
            Misreading(f"{int_other} words for a text of symbols", is_wrong=True)
            if int_other
            else None
        )
    int_missing: int = 0
    int_changed: int = 0
    int_added: int = 0
    int_longest_run: int = 0
    # Loop over the differences between the text and the transcript.
    for str_op, int_a, int_b, int_c, int_d in SequenceMatcher(
        None,
        [token.text for token in list_text],
        [token.text for token in list_said],
        autojunk=False,
    ).get_opcodes():
        if str_op == "equal":
            continue
        tuple_counts: tuple[int, int, int] = _compare(
            list_text[int_a:int_b], list_said[int_c:int_d]
        )
        int_missing += tuple_counts[0]
        int_changed += tuple_counts[1]
        int_added += tuple_counts[2]
        int_longest_run = max(int_longest_run, tuple_counts[0] + tuple_counts[1])
    if not (int_missing or int_changed or int_added):
        # Early return: read as written.
        return None
    # Normal return with the difference, in counts.
    return Misreading(
        f"of {int_expected} words, {int_missing} missing, {int_changed} changed, "
        f"{int_added} added",
        is_wrong=(
            int_missing + int_changed > max(1, int(int_expected * MAX_DIFFERENT_SHARE))
            or int_longest_run > MAX_DIFFERENT_RUN
            or 0 < int_expected <= int_missing
            or int_added > min(MAX_ADDED_WORDS, 1 + int_expected // 10)
        ),
    )
