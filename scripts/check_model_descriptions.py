#!/usr/bin/env python3
"""
Check that every quoted model description is still on its provider's page.

    poetry run python scripts/check_model_descriptions.py
    poetry run python scripts/check_model_descriptions.py --provider openai

Reads each page named in src/ai_api_unified/model_descriptions.py and looks for
each quote on it, ignoring Markdown, HTML tags, and spacing. It sends no key
and writes no file. It exits 1 when a quote is gone or a page cannot be read.

Run it whenever the model catalog changes (see AGENTS.md). When it passes, set
DATE_DESCRIPTIONS_CHECKED in model_descriptions.py to today.

It also lists the models that are not retired and have no quoted description,
so each can be looked up again.
"""

from __future__ import annotations

import argparse
import html
import os
import re
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_api_unified import (  # noqa: E402
    AIDescriptionSource,
    ModelLifecycleStatus,
    get_model_catalog,
)
from ai_api_unified.model_descriptions import (  # noqa: E402
    DICT_PUBLISHED_DESCRIPTIONS,
)

STR_USER_AGENT: str = "model-description-check"
INT_TIMEOUT_SECONDS: int = 40

# Hosts that serve a page as Markdown: host -> (suffix to drop, suffix to add).
DICT_MARKDOWN_SUFFIXES: dict[str, tuple[str, str]] = {
    "developers.openai.com": ("", ".md"),
    "platform.claude.com": ("", ".md"),
    "ai.google.dev": ("", ".md.txt"),
    "docs.aws.amazon.com": (".html", ".md"),
    "elevenlabs.io": ("", ".md"),
    "docs.voyageai.com": ("", ".md"),
    "docs.typesafe.ai": ("", ".md"),
}

RE_SCRIPT_OR_STYLE: re.Pattern[str] = re.compile(
    r"<(script|style)\b.*?</\1>", re.DOTALL | re.IGNORECASE
)
RE_TAG: re.Pattern[str] = re.compile(r"<[^>]+>")
RE_MARKDOWN_LINK: re.Pattern[str] = re.compile(r"\[([^\]]*)\]\([^)]*\)")
RE_MARKUP_CHARS: re.Pattern[str] = re.compile(r"[*`\\]")
RE_WHITESPACE: re.Pattern[str] = re.compile(r"\s+")
DICT_PLAIN_QUOTES: dict[int, str] = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}
)


def squash(str_text: str) -> str:
    """Text with tags, Markdown marks, and all spacing removed, to compare."""
    str_text = RE_SCRIPT_OR_STYLE.sub("", str_text)
    str_text = RE_TAG.sub("", str_text)
    str_text = html.unescape(str_text)
    str_text = RE_MARKDOWN_LINK.sub(r"\1", str_text)
    str_text = RE_MARKUP_CHARS.sub("", str_text)
    str_text = str_text.translate(DICT_PLAIN_QUOTES)
    # Normal return with no spacing left, so line wraps and tags cannot differ.
    return RE_WHITESPACE.sub("", str_text)


def markdown_url(str_url: str) -> str | None:
    """The Markdown form of a page, or None when its host serves only HTML."""
    str_host: str = str_url.split("/")[2]
    tuple_suffixes: tuple[str, str] | None = DICT_MARKDOWN_SUFFIXES.get(str_host)
    if tuple_suffixes is None:
        # Early return: this host has no Markdown form.
        return None
    str_drop, str_add = tuple_suffixes
    # Normal return with the suffix swapped.
    return f"{str_url.removesuffix(str_drop)}{str_add}"


def fetch(str_url: str) -> str | None:
    """A page's text, or None when it cannot be read."""
    request: urllib.request.Request = urllib.request.Request(
        str_url, headers={"User-Agent": STR_USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=INT_TIMEOUT_SECONDS) as response:
            # Normal return with the page.
            return response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, ValueError):
        # Early return: the page did not load.
        return None


def page_texts(str_url: str) -> list[str]:
    """The squashed Markdown and HTML forms of a page that could be read."""
    list_texts: list[str] = []
    # Loop over the page's forms: a quote may show in only one of them.
    for str_form_url in (markdown_url(str_url), str_url):
        if str_form_url is None:
            continue
        str_page: str | None = fetch(str_form_url)
        if str_page is not None:
            list_texts.append(squash(str_page))
    # Normal return, empty when neither form loaded.
    return list_texts


def main() -> int:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", help="check only this provider's models")
    args: argparse.Namespace = parser.parse_args()

    dict_pages: dict[str, list[str]] = {}
    list_problems: list[str] = []
    int_checked: int = 0
    # Loop over the quotes, reading each page once.
    for (str_provider, str_model), published in sorted(
        DICT_PUBLISHED_DESCRIPTIONS.items()
    ):
        if args.provider and str_provider != args.provider:
            continue
        if published.url not in dict_pages:
            dict_pages[published.url] = page_texts(published.url)
        list_texts: list[str] = dict_pages[published.url]
        int_checked += 1
        if not list_texts:
            list_problems.append(
                f"PAGE UNREADABLE  {str_provider} {str_model}\n    {published.url}"
            )
        elif not any(squash(published.text) in str_text for str_text in list_texts):
            list_problems.append(
                f"QUOTE GONE       {str_provider} {str_model}\n"
                f"    {published.url}\n    {published.text}"
            )

    print(f"Checked {int_checked} quotes on {len(dict_pages)} pages.")
    list_unquoted: list[str] = [
        f"{model.provider} {model.model}"
        for model in get_model_catalog().models
        if model.description_source is AIDescriptionSource.LIBRARY
        and model.status is not ModelLifecycleStatus.RETIRED
        and (not args.provider or model.provider == args.provider)
    ]
    if list_unquoted:
        print("\nNot retired, and no quoted description. Look each up again:")
        for str_line in list_unquoted:
            print(f"    {str_line}")
    if list_problems:
        print(f"\n{len(list_problems)} to fix:")
        for str_problem in list_problems:
            print(str_problem)
        # Early return: at least one quote needs a new look.
        return 1
    print("\nEvery quote is on its page.")
    # Normal return: nothing to fix.
    return 0


if __name__ == "__main__":
    sys.exit(main())
