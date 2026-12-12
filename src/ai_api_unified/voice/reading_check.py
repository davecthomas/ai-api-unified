"""
Compares what a speech model says it read with the text it was given.

A conversation model asked to read aloud can skip, change, answer, or add to
the text. Its transcript nearly always repeats the text as written, so any
difference is suspect, except the ways a person would read the same text: "St."
as "Street", "$5" as "five dollars", "#" as "number".

A difference is one of three kinds:

- Explained: a way of reading that this module knows, in English. The reading
  is right.
- Wrong: words missing, changed, or added, a number said as another number, or
  too little sound. No way of reading explains it.
- Unverified: a number, symbol, or abbreviation said in words this module
  cannot check, such as another language's ("3" as "tres"). This never makes a
  reading wrong on its own, since the reading may well be right.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher
from enum import Enum

# The models speak English at 9 to 19 letters per second of sound, and German
# asked to hurry at 25. Above the first, part of the text may be missing;
# above the second, it is.
MAX_LETTERS_PER_SECOND: float = 22.0
MAX_FAST_LETTERS_PER_SECOND: float = 28.0
# One Chinese character or Korean syllable takes about as long to say as this
# many letters. A Japanese kana is one beat, and takes as long as fewer.
EAST_ASIAN_LETTER_WEIGHT: float = 2.5
KANA_LETTER_WEIGHT: float = 1.5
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
# A short word may stand for a longer one that holds its letters in order
# ("NW" for "northwest"). It has at most this many letters, and the longer
# word at least this many more.
MAX_ABBREVIATION_LETTERS: int = 6
MIN_ABBREVIATED_LETTERS: int = 3
# Kana a Japanese reader may say for one Chinese character.
KANA_PER_IDEOGRAPH: int = 4
# At least this alike, two words may be spellings of one ("OK" and "okay").
MIN_ALIKE_RATIO: float = 0.6

_KANA: str = "぀-ヿ"
_EAST_ASIAN: str = f"{_KANA}㐀-䶿一-鿿가-힯"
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
_RE_KANA: re.Pattern[str] = re.compile(rf"[{_KANA}]")
_RE_IDEOGRAPH: re.Pattern[str] = re.compile("[㐀-䶿一-鿿]")
# Punctuation that is heard only as a pause.
_PAUSES: frozenset[str] = frozenset("\"'“”‘’«»()[]{},;:.!?¡¿…—–-。、！？，；：「」")
# Abbreviations, with or without a full stop. None is an English word. Others
# are known by their full stop and the lower-case word or the number after
# them ("approx. three").
_BARE_ABBREVIATIONS: frozenset[str] = frozenset(
    "dr mr mrs ms st ave blvd rd hwy vs etc jr sr inc ltd corp dept approx "
    "ft yd yds lb lbs oz kg km cm mm ml mg mph tbsp tsp hr hrs min mins sec "
    "secs mon tue tues thu thur thurs fri jan feb apr jun jul aug sep sept oct "
    "nov dec nw sw ne se incl excl appt attn bldg govt mgmt qty pkg avg "
    "misc".split()
)
_ABBREVIATIONS: frozenset[str] = _BARE_ABBREVIATIONS | frozenset(
    "prof co mt mi gov sen capt lt sgt phd str usw bzw".split()
)
# What an abbreviation is read as when that does not hold its letters in order
# or is not three letters longer.
_IRREGULAR_READINGS: dict[str, frozenset[str]] = {
    str_abbreviation: frozenset(str_readings.split())
    for str_abbreviation, str_readings in {
        "lb": "pound pounds",
        "lbs": "pound pounds",
        "oz": "ounce ounces",
        "ft": "foot feet",
        "yd": "yard",
        "kg": "kilo kilos",
        "hr": "hour hours",
        "hrs": "hours",
        "rd": "road",
        "mrs": "missus misses",
        "ms": "miz miss",
        "x": "times by",
        "etc": "and",
        "ok": "okay",
        "no": "number numbers",
        "pp": "pages",
        "wk": "week",
        "wks": "weeks",
        "yr": "year",
        "yrs": "years",
        "pt": "pint pints point points part",
    }.items()
}
_VOWELS: frozenset[str] = frozenset("aeiouy")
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
# "2/3" as "two thirds". "seconds" is left to the clock.
_NUMBER_WORDS |= {
    f"{word}s": value
    for word, value in _NUMBER_WORDS.items()
    if value > 2 and word.endswith(("d", "h"))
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
# What a reader says for a symbol that changes an amount, so one left out is a
# missing word. The minus sign is one only before a number.
_SIGN_WORDS: dict[str, frozenset[str]] = {
    str_sign: frozenset(str_names.split())
    for str_sign, str_names in {
        "$": "dollar dollars cent cents",
        "€": "euro euros cent cents",
        "£": "pound pounds pence penny",
        "¥": "yen yuan",
        "%": "percent per cent por ciento pour prozent cento",
        "-": "minus negative",
    }.items()
}
_AMOUNT_SYMBOLS: frozenset[str] = frozenset(_SIGN_WORDS) - {"-"}
# "A dollar fifty" is 1.50 and "a third" is 1/3.
_COUNTED_ONCE: frozenset[str] = frozenset(
    "dollar euro pound cent half quarter third fourth fifth sixth seventh eighth "
    "ninth tenth".split()
)
# Said with one of these, a zero before the decimal point may go unsaid:
# "$0.99" as "ninety-nine cents", "0.5" as "point five".
_PART_WORDS: frozenset[str] = frozenset({"point", "cent", "cents", "pence", "penny"})
# A number with this many digits may be said one digit at a time.
MIN_DIGITS_SAID_SINGLY: int = 7
# "Two and a half" is 2.5.
_SPOKEN_DECIMALS: dict[tuple[str, ...], list[str]] = {
    ("and", "a", "half"): ["point", "five"],
    ("and", "a", "quarter"): ["point", "two", "five"],
    ("and", "three", "quarters"): ["point", "seven", "five"],
}
# Symbols a reader says in words, in any language. An emoji or a markup mark is
# named or left out.
_WORD_SYMBOLS: frozenset[str] = frozenset("&@#+=/×÷°<>~^*")
# Marks that join two numbers into one: "12.50", "1/2".
_NUMBER_MARKS: frozenset[str] = frozenset(".,/")
# Words that turn a sentence around, so none may be left out or added.
_NEGATIONS: frozenset[str] = frozenset(
    "not no never cannot cant dont doesnt didnt wont wouldnt shouldnt couldnt "
    "isnt arent wasnt werent hasnt havent hadnt mustnt neednt aint".split()
)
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
    # A word that may be an abbreviation: one known without its full stop
    # ("tbsp"), one in capitals ("NW"), or one without a vowel ("mfr"). Said
    # in full or as written; otherwise it is a word like any other.
    SHORT = "short"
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
            small or could not be checked, and may be how the model reads
            this text.
        differences: Words missing, changed, or added. Of two readings, the
            one with fewer is closer to the text.
        unverified: Numbers, symbols, and abbreviations said in words this
            module cannot check.
        unverified_numbers: How many of those are numbers. Only another
            reading in the same words settles one.
        is_brief: The sound is short for the text: the speech is fast, or
            part of it is missing. Another reading of about the same length
            settles it.
    """

    reason: str
    is_wrong: bool
    differences: int = 0
    unverified: int = 0
    unverified_numbers: int = 0
    is_brief: bool = False


@dataclass
class _Difference:
    """How one stretch of the text differs from what was said in its place."""

    missing: int = 0
    changed: int = 0
    # Numbers, words, and symbols said in words that cannot be checked.
    unverified: int = 0
    # How many of those are numbers.
    unverified_numbers: int = 0
    # A number was said as another number, or without its minus sign or its
    # scale.
    is_wrong_number: bool = False
    # Words said that nothing in the stretch accounts for.
    added: int = 0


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


def _tokens(str_text: str, bool_spoken: bool = False) -> list[_Token]:
    """
    The text's words, numbers, and symbols, with how each must be read.

    Args:
        str_text: The text, or a transcript of it.
        bool_spoken: This is a transcript, where the hyphen of "twenty-six"
            is spelling and stands for nothing in the text.

    Returns:
        The tokens, in order.
    """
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
    # A short word in capitals may be an abbreviation ("NW", "USD").
    set_capitals: set[str] = {
        _fold(str_word)
        for str_word in re.findall(r"[^\W\d_]+", str_text)
        if str_word.isupper() and 2 <= len(str_word) <= MAX_ABBREVIATION_LETTERS
    }
    # Loop over the tokens, leaving out punctuation heard as a pause.
    for match in _RE_TOKEN.finditer(str_folded):
        str_token: str = match.group()
        str_before: str = str_folded[match.start() - 1 : match.start()]
        str_after: str = str_folded[match.end() : match.end() + 1]
        kind: _Kind = _Kind.WORD
        if (
            match.lastgroup == "word"
            and str_token in _ORDINAL_ENDINGS
            and str_before.isdigit()
        ):
            # The "nd" of "2nd" is part of its number.
            continue
        if match.lastgroup == "tag":
            kind = _Kind.SILENT
        elif match.lastgroup == "number" or (
            match.lastgroup == "word"
            # A circled digit is a digit and no decimal.
            and all(unicodedata.digit(char, None) is not None for char in str_token)
        ):
            # In one script, so that "٣" is "3".
            str_token = "".join(
                str(unicodedata.digit(char)) for char in str_token.replace(",", "")
            )
            kind = _Kind.NUMBER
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
            if bool_spoken and str_token == "-" and str_before.isalpha():
                continue
            bool_minus: bool = (
                str_token == "-" and str_after.isdigit() and not str_before.isalnum()
            )
            kind = (
                _Kind.SIGN
                if bool_minus
                or str_token in _AMOUNT_SYMBOLS
                or unicodedata.category(str_token) == "Sc"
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
        elif (
            str_token in _BARE_ABBREVIATIONS
            or str_token in set_capitals
            or (
                str_token.isascii()
                and 2 <= len(str_token) <= MAX_ABBREVIATION_LETTERS
                and _VOWELS.isdisjoint(str_token)
            )
        ):
            kind = _Kind.SHORT
        list_tokens.append(_Token(str_token, kind))
    # Normal return with the tokens, in order.
    return list_tokens


def _plain_numbers(list_words: list[str], bool_decimal: bool) -> list[str]:
    """
    The words said, with a number said in passing put plainly: "two and a
    half" as "two point five", "a dollar fifty" as "one dollar fifty".
    """
    list_plain: list[str] = []
    int_at: int = 0
    # Loop over the words, replacing each such phrase.
    while int_at < len(list_words):
        tuple_three: tuple[str, ...] = tuple(list_words[int_at : int_at + 3])
        if bool_decimal and tuple_three in _SPOKEN_DECIMALS and list_plain:
            list_plain += _SPOKEN_DECIMALS[tuple_three]
            int_at += 3
            continue
        str_word: str = list_words[int_at]
        if str_word in ("a", "an") and tuple_three[1:2] in (
            (str_unit,) for str_unit in _COUNTED_ONCE
        ):
            str_word = "one"
        list_plain.append(str_word)
        int_at += 1
    # Normal return with the words, in order.
    return list_plain


def _numbers_in(list_words: list[str], bool_by_digit: bool = False) -> list[str]:
    """
    The numbers among the words, as digits: "nineteen ten" is 19 and 10.

    Args:
        list_words: The words, folded.
        bool_by_digit: Each number word is a number of its own, as in a
            telephone number: "eight hundred five five" is 800, 5, and 5.

    Returns:
        The numbers, in order.
    """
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
            if int_part is not None and (bool_by_digit or not 0 < int_value < int_room):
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
    list_text: list[str],
    list_spoken: list[str],
    *,
    bool_decimal: bool,
    bool_apart: bool,
) -> bool:
    """
    Whether the numbers spoken are the numbers written. They may be grouped
    another way: "2026" as "twenty twenty-six".

    Args:
        list_text: The numbers written, as digits.
        list_spoken: The words said.
        bool_decimal: The numbers written are the parts of a decimal.
        bool_apart: No number said may span two of those written: "1.23" is
            not "twelve point three", nor "1/2" "twelve".
    """
    if bool_decimal and len(list_text) == 2 and list_spoken.count("point") == 1:
        int_point: int = list_spoken.index("point")
        str_whole: str = "".join(_numbers_in(list_spoken[:int_point]))
        str_part: str = "".join(_numbers_in(list_spoken[int_point + 1 :]))
        # Early return: "12.50" may be "twelve point five", and "0.05" is not
        # "point five".
        return (str_whole.lstrip("0"), str_part.rstrip("0")) == (
            list_text[0].lstrip("0"),
            list_text[1].rstrip("0"),
        )
    bool_date: bool = not _MONTHS.keys().isdisjoint(list_spoken)
    if bool_date:
        # A date's parts may change places, so the longest is looked for first.
        list_spoken = [_MONTHS.get(str_word, str_word) for str_word in list_spoken]
        list_text = sorted(list_text, key=len, reverse=True)
    # "$0.99" as "ninety-nine cents" and "0.5" as "point five".
    bool_zero_unsaid: bool = bool_decimal and not _PART_WORDS.isdisjoint(list_spoken)

    def _are_said(list_said: list[str]) -> bool:
        str_said: str = "".join(list_said)
        int_all: int = len(str_said)
        # Where one number said ends and the next starts.
        set_ends: set[int] = {
            sum(map(len, list_said[:int_count]))
            for int_count in range(len(list_said) + 1)
        }
        # Loop over the written numbers, taking each out of those said.
        for int_index, str_number in enumerate(list_text):
            str_short: str = str_number.lstrip("0") or "0"
            for str_form in (str_number, str_short):
                int_at: int = str_said.find(str_form)
                if (
                    bool_apart
                    and not bool_date
                    and int_all - len(str_said) + len(str_form) not in set_ends
                ):
                    continue
                if int_at == 0 or (bool_date and int_at > 0):
                    str_said = str_said[:int_at] + str_said[int_at + len(str_form) :]
                    break
            else:
                if bool_zero_unsaid and int_index == 0 and str_short == "0":
                    continue
                # Early return: this number was not said.
                return False
        # Normal return: no other number was said.
        return not str_said

    # Normal return. A long number may be said digit by digit, with "eight
    # hundred" among the digits.
    return _are_said(_numbers_in(list_spoken)) or (
        sum(map(len, list_text)) >= MIN_DIGITS_SAID_SINGLY
        and _are_said(_numbers_in(list_spoken, bool_by_digit=True))
    )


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


def _abbreviates(str_short: str, str_long: str) -> bool:
    """Whether the short word may stand for the long one: "tbsp", "tablespoons"."""
    if not (
        2 <= len(str_short) <= MAX_ABBREVIATION_LETTERS
        and len(str_long) >= len(str_short) + MIN_ABBREVIATED_LETTERS
        and str_long.startswith(str_short[0])
    ):
        # Early return: one letter, too long, too near in length, or another
        # first letter.
        return False
    iter_long = iter(str_long)
    # Normal return: the long word holds its letters, in order.
    return all(char in iter_long for char in str_short)


def _sign_names(str_sign: str) -> frozenset[str]:
    """What a reader says for a sign: "dollars" for "$", "rupees" for "₹"."""
    set_names: set[str] = set(_SIGN_WORDS.get(str_sign, ()))
    if not set_names:
        set_names = set(
            re.findall("[a-z]+", unicodedata.name(str_sign, "").lower())
        ) - {"sign"}
        set_names |= {f"{str_name}s" for str_name in set_names}
    # Normal return with the names.
    return frozenset(set_names)


def _is_moved(list_text: list[_Token], list_said: list[_Token]) -> bool:
    """Whether a word of the text was said on the other side of a number."""
    list_fixed: list[str] = [
        token.text for token in list_text if token.kind in (_Kind.WORD, _Kind.NUMBER)
    ]
    list_heard: list[str] = [
        token.text for token in list_said if token.text in set(list_fixed)
    ]
    # Normal return: the same words and numbers, in another order.
    return list_heard != list_fixed and sorted(list_heard) == sorted(list_fixed)


def _takes_words(str_symbol: str, bool_by_number: bool) -> bool:
    """
    Whether a reader says the symbol in words, in any language: "&", "€", and
    by a number the colon of "14:30".
    """
    # Normal return; a markup tag is longer than one character.
    return len(str_symbol) == 1 and (
        str_symbol in _WORD_SYMBOLS
        or str_symbol in _AMOUNT_SYMBOLS
        or unicodedata.category(str_symbol) == "Sc"
        or (bool_by_number and str_symbol in _PAUSES)
    )


def _reads(str_abbreviation: str, str_word: str) -> bool:
    """Whether the word is what a reader says for the abbreviation."""
    # Normal return: "Mon" as "Monday", "tbsp" as "tablespoons", "lb" as
    # "pounds". A number is never one.
    return (
        not str_word.isdigit()
        and str_word not in _NUMBER_WORDS
        and str_word not in _SCALE_WORDS
        and (
            str_word.startswith(str_abbreviation)
            or _abbreviates(str_abbreviation, str_word)
            or str_word in _IRREGULAR_READINGS.get(str_abbreviation, ())
        )
    )


def _reading_of(
    str_abbreviation: str,
    list_rest: list[str],
    list_left: list[str],
    bool_guess: bool,
) -> tuple[int, int, bool] | None:
    """
    Where, among the words said, the abbreviation was read.

    Args:
        str_abbreviation: The abbreviation, folded.
        list_rest: The words said in its stretch.
        list_left: Those of them that nothing else explains.
        bool_guess: A word with its first letter may be its reading.

    Returns:
        The bounds of its reading in `list_rest`, and whether the reading
        holds its letters. None when it has no reading.
    """
    # Loop over the words said, looking for its letters as written or spelled
    # out: "pm" as "p m".
    for int_start in range(len(list_rest)):
        for int_end in range(
            int_start + 1,
            min(len(list_rest), int_start + len(str_abbreviation)) + 1,
        ):
            if "".join(list_rest[int_start:int_end]) == str_abbreviation:
                # Early return: said by its letters.
                return int_start, int_end, True
    # Loop over the words said, looking for one word and then for several
    # ("mph" as "miles per hour") that it stands for.
    for int_length in range(1, WORDS_PER_ABBREVIATION + 1):
        for int_start in range(len(list_rest) - int_length + 1):
            list_window: list[str] = list_rest[int_start : int_start + int_length]
            if int_length == 1 and _reads(str_abbreviation, list_window[0]):
                # Early return: one word reads it.
                return int_start, int_start + 1, True
            if (
                int_length > 1
                and all(str_word in list_left for str_word in list_window)
                and _abbreviates(str_abbreviation, "".join(list_window))
            ):
                # Early return: these words read it.
                return int_start, int_start + int_length, True
    # "No." may be "number", but not "street".
    str_guess: str | None = next(
        (
            str_word
            for str_word in list_left
            if bool_guess and str_word[:1] == str_abbreviation[0]
        ),
        None,
    )
    if str_guess is None:
        # Early return: nothing said reads it.
        return None
    int_at: int = list_rest.index(str_guess)
    # Normal return with a word that may read it.
    return int_at, int_at + 1, False


def _in_number(token: _Token) -> bool:
    """Whether the token is a number, or the mark inside "12.50" or "1/2"."""
    # Normal return.
    return token.kind is _Kind.NUMBER or token.text in _NUMBER_MARKS


def _widened(
    list_text: list[_Token], int_a: int, int_b: int, int_c: int, int_d: int, int_n: int
) -> tuple[int, int, int, int, int]:
    """
    The stretch with the rest of the decimal or fraction it starts or ends in,
    which was said as written: "12.50" when only its "50" differs.
    """
    # Loop over the tokens before it, then over those after it, while they
    # belong to one number with the token next to them.
    while (
        0 < int_a < len(list_text)
        and _in_number(list_text[int_a - 1])
        and _in_number(list_text[int_a])
        and (list_text[int_a - 1].kind, list_text[int_a].kind).count(_Kind.NUMBER) == 1
    ):
        int_a, int_c = int_a - 1, int_c - 1
        int_n += list_text[int_a].kind is _Kind.NUMBER
    while (
        0 < int_b < len(list_text)
        and _in_number(list_text[int_b - 1])
        and _in_number(list_text[int_b])
        and (list_text[int_b - 1].kind, list_text[int_b].kind).count(_Kind.NUMBER) == 1
    ):
        int_n += list_text[int_b].kind is _Kind.NUMBER
        int_b, int_d = int_b + 1, int_d + 1
    # Normal return with the wider bounds.
    return int_a, int_b, int_c, int_d, int_n


def _stretches(
    list_text: list[_Token], list_said: list[_Token]
) -> list[tuple[int, int, int, int, int]]:
    """
    Where the text and the transcript differ.

    A number between two differences is part of them, since a reader may move
    a word across it: "14:30 Uhr" as "14 Uhr 30", "$20" as "20 dollars".

    Returns:
        For each stretch, its bounds in the text, its bounds in the
        transcript, and how many such numbers it holds. Those were said as
        written.
    """
    list_stretches: list[tuple[int, int, int, int, int]] = []
    tuple_open: tuple[int, int, int, int] | None = None
    int_joined: int = 0
    list_opcodes: list[tuple[str, int, int, int, int]] = SequenceMatcher(
        None,
        [token.text for token in list_text],
        [token.text for token in list_said],
        autojunk=False,
    ).get_opcodes()
    # Loop over the matcher's steps, joining each difference to the one before
    # it when only numbers lie between them.
    for int_index, (str_op, int_a, int_b, int_c, int_d) in enumerate(list_opcodes):
        if str_op != "equal":
            tuple_open = (
                (tuple_open[0], int_b, tuple_open[2], int_d)
                if tuple_open
                else (int_a, int_b, int_c, int_d)
            )
        elif tuple_open and (
            int_index + 1 < len(list_opcodes)
            and all(_in_number(token) for token in list_text[int_a:int_b])
        ):
            int_joined += sum(
                token.kind is _Kind.NUMBER for token in list_text[int_a:int_b]
            )
        elif tuple_open:
            list_stretches.append((*tuple_open, int_joined))
            tuple_open, int_joined = None, 0
    if tuple_open:
        list_stretches.append((*tuple_open, int_joined))
    # Normal return with the stretches, in order.
    return [_widened(list_text, *tuple_stretch) for tuple_stretch in list_stretches]


def _compare(
    list_text: list[_Token], list_said: list[_Token], int_joined: int = 0
) -> _Difference:
    """
    Compares a stretch of the text with what was said in its place.

    Args:
        list_text: The text's tokens; may be empty.
        list_said: The transcript's tokens there; may be empty.
        int_joined: How many of the text's numbers were said as written.

    Returns:
        What is missing, changed, unverified, and added. Words a person might
        have read out for the same text count as none.
    """
    difference: _Difference = _Difference()
    list_spoken: list[str] = [
        "point" if t.text == "." else t.text
        for i, t in enumerate(list_said)
        if t.kind not in _SYMBOL_KINDS
        # The point of "12.5", not that of "a.m."
        or (
            t.text == "."
            and 0 < i < len(list_said) - 1
            and list_said[i - 1].kind is list_said[i + 1].kind is _Kind.NUMBER
        )
    ]
    list_symbols: list[str] = [t.text for t in list_text if t.kind in _SYMBOL_KINDS]
    list_free: list[str] = [t.text for t in list_text if t.kind is _Kind.FREE]
    list_numeric: list[str] = [
        t.text
        for t in list_text
        if t.kind is _Kind.NUMBER or (t.kind is _Kind.WORD and t.text in _NUMERIC_WORDS)
    ]
    # "1.500" is a thousand and a half in some languages.
    bool_decimal: bool = (
        bool(list_numeric)
        and not {".", ","}.isdisjoint(list_symbols)
        and len(list_numeric[-1]) != 3
    )
    if list_numeric:
        list_spoken = _plain_numbers(list_spoken, bool_decimal)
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
    # How many of them the text's words and abbreviations account for.
    int_may_say: int = 0
    bool_scaled: bool = not _SCALE_LETTERS.keys().isdisjoint(list_free) and _amounts_in(
        [t.text for t in list_text]
    ) == _amounts_in([t.text for t in list_said])
    if bool_scaled:
        # "$5M" was read as "five million dollars".
        list_free = [
            str_free for str_free in list_free if str_free not in _SCALE_LETTERS
        ]

    # An abbreviation takes the word said for it, so that "Jan" for "January"
    # is not read as a month's number, nor "Q" for "quarter" as a fraction.
    list_rest: list[str] = list(list_spoken)
    list_left: list[str] = list(list_other)

    def _take(int_start: int, int_end: int) -> None:
        # Loop over the words taken; a gap is left so that the numbers on
        # either side stay apart.
        for int_at in range(int_start, int_end):
            if list_rest[int_at] in list_left:
                list_left.remove(list_rest[int_at])
            list_rest[int_at] = ""

    bool_free_read: bool = False
    # Loop over the abbreviations, taking what was said for each.
    for str_free in list_free:
        tuple_free: tuple[int, int, bool] | None = _reading_of(
            str_free, list_rest, list_left, bool_guess=True
        )
        if tuple_free is None:
            # It may be said in words this module does not know: "e.g." as
            # "for example".
            int_may_say += WORDS_PER_ABBREVIATION
            # "$5M" was read as "five dollars" or "$5 billion".
            difference.is_wrong_number |= str_free in _SCALE_LETTERS
            continue
        bool_free_read = True
        difference.unverified += not tuple_free[2]
        _take(*tuple_free[:2])
    list_words: list[str] = []
    # Loop over the text's plain words; one that may be an abbreviation is
    # said in full or is a word like any other.
    for token in list_text:
        if token.kind is _Kind.SHORT:
            tuple_short: tuple[int, int, bool] | None = _reading_of(
                token.text, list_rest, list_left, bool_guess=False
            )
            if tuple_short is not None:
                # "NW" as "northwest" is known; "mfr" as "manufacturer" is
                # likely.
                difference.unverified += (
                    token.text not in _ABBREVIATIONS
                    and token.text not in _IRREGULAR_READINGS
                )
                _take(*tuple_short[:2])
                continue
        if token.kind is _Kind.SHORT or (
            token.kind is _Kind.WORD and token.text not in _NUMERIC_WORDS
        ):
            list_words.append(token.text)
    int_may_say += len(list_words)
    if list_free and not bool_free_read:
        if not list_left:
            difference.missing += 1
        elif not list_words:
            difference.changed += 1

    # Words said that may be a sign or a number in another language.
    int_claimed: int = 0
    set_said: set[str] = {t.text for t in list_said} | set(list_spoken)
    # Loop over the signs; each is said by its name.
    for token in list_text:
        if token.kind is not _Kind.SIGN or not (
            {token.text} | _sign_names(token.text)
        ).isdisjoint(set_said):
            continue
        if len(list_left) - len(list_words) > int_claimed:
            # "$20" as "20 dólares".
            difference.unverified += 1
            int_claimed += 1
        else:
            # "-4" was read as "four", or "$5" as "five".
            difference.missing += 1
            difference.is_wrong_number |= token.text == "-"

    if int_joined and _is_moved(list_text, list_said):
        if _PAUSES.isdisjoint(list_symbols):
            # "12 boxes" was read as "boxes 12".
            difference.changed += 1
        else:
            # "14:30 Uhr" as "14 Uhr 30".
            difference.unverified += 1

    list_written: list[str] = _numbers_in(list_numeric)
    if (
        list_numeric
        and not bool_scaled
        and not _numbers_agree(
            list_written,
            list_rest,
            bool_decimal=bool_decimal,
            bool_apart=bool_decimal or "/" in list_symbols,
        )
    ):
        set_written: set[str] = {
            str_number.lstrip("0") or "0" for str_number in list_written
        }
        # Those said as written are not in doubt.
        int_in_doubt: int = max(1, len(list_numeric) - int_joined)
        if len(list_left) - len(list_words) > int_claimed and all(
            (str_number.lstrip("0") or "0") in set_written
            for str_number in _numbers_in(list_rest)
        ):
            # No other number was said, and words were that are no English
            # numbers: perhaps another language's.
            difference.unverified += int_in_doubt
            difference.unverified_numbers += int_in_doubt
            int_may_say += sum(2 + 2 * len(str_number) for str_number in list_numeric)
        else:
            # Another number was said, or none.
            difference.missing += int_in_doubt
            difference.is_wrong_number = True

    iter_rest = iter(list_rest)
    if (
        list_words
        and "".join(list_words) != "".join(list_left)
        # "50 euro" as "euro 50": said, though "euro" is also a symbol's name.
        and not all(str_word in iter_rest for str_word in list_words)
    ):
        if (
            list_left
            and all(_RE_IDEOGRAPH.fullmatch(str_word) for str_word in list_words)
            and all(_RE_KANA.fullmatch(str_word) for str_word in list_left)
        ):
            # Chinese characters as the kana a Japanese reader says for them.
            difference.unverified += 1
            int_may_say += (KANA_PER_IDEOGRAPH - 1) * len(list_words)
        elif list_left and _are_alike(list_words, list_left):
            difference.changed += len(list_words)
        else:
            difference.missing += len(list_words)

    # A word left over may be a symbol in another language ("&" as "y"), when
    # no symbol here was said by a name this module knows.
    int_over: int = max(0, len(list_left) - int_may_say - int_claimed)
    int_absorbed: int = 0
    if set_names.isdisjoint(list_spoken):
        int_absorbed = min(
            int_over,
            sum(
                token.kind is _Kind.SILENT
                and _takes_words(token.text, bool(list_numeric))
                for token in list_text
            ),
        )
    difference.unverified += int_absorbed
    difference.added = int_over - int_absorbed

    # Normal return with the counts.
    return difference


def spoken_words(str_transcript: str) -> list[str]:
    """The words and numbers of a transcript, to tell if two readings match."""
    # Normal return without the symbols.
    return [
        token.text
        for token in _tokens(str_transcript, bool_spoken=True)
        if token.kind is not _Kind.SILENT
    ]


def _negations(list_tokens: list[_Token]) -> int:
    """How many words turn a sentence around; the "No." of "No. 5" does not."""
    # Normal return with the count: "can't" and "cannot" are one each.
    return sum(
        token.text in _NEGATIONS and token.kind is not _Kind.FREE
        for token in list_tokens
    )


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
    list_said: list[_Token] = _tokens(str_transcript, bool_spoken=True)
    int_expected: int = sum(
        token.kind in (_Kind.WORD, _Kind.SHORT, _Kind.NUMBER) for token in list_text
    )
    float_letters: float = sum(
        (
            KANA_LETTER_WEIGHT
            if _RE_KANA.match(token.text)
            else (
                EAST_ASIAN_LETTER_WEIGHT
                if _RE_EAST_ASIAN.match(token.text)
                else len(token.text)
            )
        )
        for token in list_text
        if token.kind not in _SYMBOL_KINDS
    )
    str_sound: str = (
        f"{float_seconds:.1f} seconds of sound for {float_letters:.0f} letters"
    )
    if (
        float_seconds * MAX_FAST_LETTERS_PER_SECOND < float_letters
        or float_seconds > SPARE_SECONDS + MAX_SECONDS_PER_CHARACTER * len(str_text)
    ):
        # Early return: the audio is silent, stops before the text does, or
        # goes on long after it.
        return Misreading(str_sound, is_wrong=True)
    # Fast speech, or audio that stops a little before the text does.
    bool_brief: bool = float_seconds * MAX_LETTERS_PER_SECOND < float_letters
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
    int_unverified: int = 0
    int_unverified_numbers: int = 0
    bool_wrong_number: bool = False
    int_longest_run: int = 0
    # Loop over the differences between the text and the transcript.
    for int_a, int_b, int_c, int_d, int_joined in _stretches(list_text, list_said):
        difference: _Difference = _compare(
            list_text[int_a:int_b], list_said[int_c:int_d], int_joined
        )
        int_missing += difference.missing
        int_changed += difference.changed
        int_added += difference.added
        int_unverified += difference.unverified
        int_unverified_numbers += difference.unverified_numbers
        bool_wrong_number |= difference.is_wrong_number
        int_longest_run = max(int_longest_run, difference.missing + difference.changed)
    int_differences: int = int_missing + int_changed + int_added
    if not (int_differences or int_unverified or bool_brief):
        # Early return: read as written.
        return None
    # Normal return with the difference, in counts.
    return Misreading(
        f"of {int_expected} words, {int_missing} missing, {int_changed} changed, "
        f"{int_added} added, {int_unverified} unverified"
        + (f"; {str_sound}" if bool_brief else ""),
        is_wrong=(
            bool_wrong_number
            or (int_differences > 0 and _negations(list_text) != _negations(list_said))
            or int_missing + int_changed
            > max(1, int(int_expected * MAX_DIFFERENT_SHARE))
            or int_longest_run > MAX_DIFFERENT_RUN
            # Nothing of the text was heard as written.
            or 0 < int_expected <= int_missing + int_unverified_numbers
            or int_added > min(MAX_ADDED_WORDS, 1 + int_expected // 10)
        ),
        differences=int_differences,
        unverified=int_unverified,
        unverified_numbers=int_unverified_numbers,
        is_brief=bool_brief,
    )
