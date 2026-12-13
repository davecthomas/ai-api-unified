"""
Built-in tools: tools the provider runs for the model.

A caller's own tool (AITool) is described by the caller and run by the
caller. A built-in tool is one the provider already has: the caller names
it, the provider runs it during the request, and the model reads the
results before it answers. Web search is the common one.

Each provider has its own name and request shape for the same tool. This
module holds the provider-neutral names (AIBuiltinToolKind), the request
type (AIBuiltinTool), what a turn reports back (uses and AISource), and the
per-use fees. Each engine maps a kind onto its provider's tool, and lists
the kinds its model accepts in `capabilities.builtin_tools`.

What a built-in tool reads never passes the library's input guardrails:
the provider fetches the pages and hands them to the model inside one
request. Output guardrails still check the answer.
"""

from __future__ import annotations

from contextvars import ContextVar
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Any, Iterable, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AIBuiltinToolKind(str, Enum):
    """
    The built-in tools the library can ask a provider to run.

    WEB_SEARCH: The model searches the web and reads the results.
    WEB_FETCH: The model reads the page at a URL the conversation names.
    """

    WEB_SEARCH = "web_search"
    WEB_FETCH = "web_fetch"


class AIBuiltinToolOption(str, Enum):
    """
    What a model's built-in tools accept beyond the kind itself. A model's
    capabilities list the ones it has, so a caller can leave out what the
    provider would refuse.

    MAX_USES: A limit on how many times a tool runs (`max_uses`).
    DOMAIN_FILTERS: `allowed_domains` and `blocked_domains`.
    WITH_OWN_TOOLS: Built-in tools on the same call as the caller's own
        `tools`.
    """

    MAX_USES = "max_uses"
    DOMAIN_FILTERS = "domain_filters"
    WITH_OWN_TOOLS = "with_own_tools"


# Longest list of domains a filter may carry; OpenAI's limit, the lowest.
INT_MAX_FILTER_DOMAINS: int = 100


class AIBuiltinTool(BaseModel):
    """
    One built-in tool offered to the model for a call.

    Attributes:
        kind: Which built-in tool.
        max_uses: Most times the model may use it in the call. Engines
            whose provider has no such limit ignore it.
        allowed_domains: Only these domains may be searched or fetched.
            Bare domains, no scheme: `example.com`, `docs.example.com`.
        blocked_domains: These domains are never searched or fetched. Set
            this or allowed_domains, not both.

    An engine whose provider has no domain filter refuses a call that sets
    one, so a filter is never dropped without notice.
    """

    model_config = ConfigDict(frozen=True)

    kind: AIBuiltinToolKind
    max_uses: int | None = Field(default=None, ge=1)
    allowed_domains: tuple[str, ...] | None = None
    blocked_domains: tuple[str, ...] | None = None

    @field_validator("allowed_domains", "blocked_domains", mode="before")
    @classmethod
    def _clean_domains(cls, value: Any) -> Any:
        """Strips each domain; rejects a scheme, an empty entry, a long list."""
        if value is None:
            # Early return: no filter.
            return None
        if isinstance(value, str):
            raise ValueError("a domain filter is a list of domains, not a string.")
        list_domains: list[str] = []
        # Loop over the domains so each is checked and trimmed.
        for raw_domain in value:
            str_domain: str = str(raw_domain).strip().lower()
            if not str_domain or "://" in str_domain:
                raise ValueError(
                    f"{raw_domain!r} is not a bare domain such as 'example.com'."
                )
            list_domains.append(str_domain)
        if len(list_domains) > INT_MAX_FILTER_DOMAINS:
            raise ValueError(
                f"a domain filter holds at most {INT_MAX_FILTER_DOMAINS} domains."
            )
        # Normal return with the cleaned list, or None for an empty one.
        return tuple(list_domains) or None

    @model_validator(mode="after")
    def _one_filter(self) -> "AIBuiltinTool":
        """Refuses allowed_domains and blocked_domains together."""
        if self.allowed_domains and self.blocked_domains:
            raise ValueError("set allowed_domains or blocked_domains, not both.")
        # Normal return with the valid tool.
        return self

    @property
    def has_domain_filter(self) -> bool:
        """True when the tool carries an allow or a block list."""
        # Normal return with the flag.
        return bool(self.allowed_domains or self.blocked_domains)


class AISource(BaseModel):
    """
    One web page a built-in tool gave the model for its answer.

    Attributes:
        url: The page's address. Gemini returns a Google redirect address
            that leads to the page.
        title: The page's title, or its domain when the provider gives
            only that; None when the provider gives neither.
    """

    model_config = ConfigDict(frozen=True)

    url: str
    title: str | None = None


def normalize_builtin_tools(value: Any) -> tuple[AIBuiltinTool, ...]:
    """
    Turns a caller's built-in tool list into validated tools.

    Args:
        value: None, or a list whose entries are each an AIBuiltinTool, an
            AIBuiltinToolKind, a kind's name (`"web_search"`), or a mapping
            of AIBuiltinTool fields.

    Returns:
        The tools, in the caller's order; empty for None or an empty list.

    Raises:
        ValueError: An entry is not a built-in tool, or a kind repeats.
    """
    if value is None:
        # Early return: the call offers no built-in tools.
        return ()
    if isinstance(value, (str, AIBuiltinTool, AIBuiltinToolKind, Mapping)):
        value = [value]
    list_tools: list[AIBuiltinTool] = []
    set_kinds: set[AIBuiltinToolKind] = set()
    # Loop over the entries so each becomes one validated tool.
    for entry in value:
        tool: AIBuiltinTool
        if isinstance(entry, AIBuiltinTool):
            tool = entry
        elif isinstance(entry, Mapping):
            tool = AIBuiltinTool(**entry)
        else:
            try:
                tool = AIBuiltinTool(kind=AIBuiltinToolKind(entry))
            except ValueError:
                str_known: str = ", ".join(kind.value for kind in AIBuiltinToolKind)
                raise ValueError(
                    f"{entry!r} is not a built-in tool. Known: {str_known}."
                ) from None
        if tool.kind in set_kinds:
            raise ValueError(f"built-in tool {tool.kind.value!r} is listed twice.")
        set_kinds.add(tool.kind)
        list_tools.append(tool)
    # Normal return with the validated tools.
    return tuple(list_tools)


# The built-in tools of the call now running, set by the public call and
# read by the engine that builds the provider request.
BUILTIN_TOOLS_CALL: ContextVar[tuple[AIBuiltinTool, ...]] = ContextVar(
    "ai_api_unified_builtin_tools_call", default=()
)


def builtin_tools_for_call() -> tuple[AIBuiltinTool, ...]:
    """The built-in tools of the call now running; empty when it has none."""
    # Normal return with the call's tools.
    return BUILTIN_TOOLS_CALL.get()


def builtin_tool_for_call(kind: AIBuiltinToolKind) -> AIBuiltinTool | None:
    """The running call's tool of one kind, or None when it did not ask."""
    # Loop over the call's tools to find the kind.
    for tool in BUILTIN_TOOLS_CALL.get():
        if tool.kind == kind:
            # Early return with the tool.
            return tool
    # Normal return: the call did not offer this kind.
    return None


class AIBuiltinToolReport(BaseModel):
    """
    What a turn's built-in tools did.

    Attributes:
        uses: How many times each kind ran, keyed by the kind's name. A
            kind that was offered and not used is absent.
        sources: The pages the answer cites, in the order first cited,
            each once.
    """

    uses: dict[str, int] = Field(default_factory=dict)
    sources: list[AISource] = Field(default_factory=list)

    def add_use(self, kind: AIBuiltinToolKind, int_count: int = 1) -> None:
        """Counts uses of one kind."""
        if int_count > 0:
            self.uses[kind.value] = self.uses.get(kind.value, 0) + int_count

    def add_source(self, url: Any, title: Any = None) -> None:
        """Adds one cited page, unless it is already listed or has no URL."""
        if not isinstance(url, str) or not url.strip():
            # Early return: nothing to cite.
            return
        str_url: str = url.strip()
        if any(source.url == str_url for source in self.sources):
            # Early return: already listed.
            return
        str_title: str | None = (
            title.strip() if isinstance(title, str) and title.strip() else None
        )
        self.sources.append(AISource(url=str_url, title=str_title))

    def merge(self, other: "AIBuiltinToolReport") -> None:
        """Adds another report's uses and sources to this one."""
        # Loop over the other report's counts.
        for str_kind, int_count in other.uses.items():
            self.uses[str_kind] = self.uses.get(str_kind, 0) + int_count
        # Loop over the other report's sources, keeping each once.
        for source in other.sources:
            self.add_source(source.url, source.title)


# Where send_prompt_with_result collects the report of the prompt it sends;
# None outside such a call.
BUILTIN_TOOL_REPORT_SINK: ContextVar[list[AIBuiltinToolReport] | None] = ContextVar(
    "ai_api_unified_builtin_tool_report_sink", default=None
)


# ── Fees ─────────────────────────────────────────────────────────────────────

# Result-summary metadata keys that carry a call's use counts to pricing:
# this prefix plus the kind's name.
BUILTIN_TOOL_USES_METADATA_PREFIX: str = "builtin_tool_uses_"

PROVIDER_ANTHROPIC: str = "anthropic"
PROVIDER_OPENAI: str = "openai"
PROVIDER_GOOGLE: str = "google"
PROVIDER_BEDROCK: str = "bedrock"

BUILTIN_TOOL_FEES_EFFECTIVE_DATE: date = date(2026, 12, 13)


class AIBuiltinToolFee(BaseModel):
    """
    What a provider charges for one use of a built-in tool, on top of tokens.

    Attributes:
        usd_per_use: Dollars for one use; zero when the provider charges
            tokens only.
        source: The provider's pricing page.
        note: What a "use" is for this provider, when it needs saying.
    """

    model_config = ConfigDict(frozen=True)

    usd_per_use: Decimal
    source: str
    note: str | None = None


URL_ANTHROPIC_PRICING: str = "https://platform.claude.com/docs/en/about-claude/pricing"
URL_OPENAI_PRICING: str = "https://developers.openai.com/api/docs/pricing"
URL_GOOGLE_PRICING: str = "https://ai.google.dev/gemini-api/docs/pricing"

# List prices, read from the providers' pricing pages on the effective
# date. A provider's free allowance is not subtracted, so a reported fee is
# the most the use can cost. A pair missing here is unpriced: the use is
# counted and its fee is left out of the cost.
DICT_BUILTIN_TOOL_FEES: dict[tuple[str, AIBuiltinToolKind], AIBuiltinToolFee] = {
    (PROVIDER_ANTHROPIC, AIBuiltinToolKind.WEB_SEARCH): AIBuiltinToolFee(
        usd_per_use=Decimal("0.01"),
        source=URL_ANTHROPIC_PRICING,
        note="$10 per 1,000 searches; a search that errors is not billed.",
    ),
    (PROVIDER_ANTHROPIC, AIBuiltinToolKind.WEB_FETCH): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source=URL_ANTHROPIC_PRICING,
        note="Tokens only.",
    ),
    (PROVIDER_OPENAI, AIBuiltinToolKind.WEB_SEARCH): AIBuiltinToolFee(
        usd_per_use=Decimal("0.01"),
        source=URL_OPENAI_PRICING,
        note="$10 per 1,000 search calls, plus the search content as tokens.",
    ),
    (PROVIDER_GOOGLE, AIBuiltinToolKind.WEB_SEARCH): AIBuiltinToolFee(
        usd_per_use=Decimal("0.014"),
        source=URL_GOOGLE_PRICING,
        note=(
            "$14 per 1,000 search queries on Gemini 3 and later, after a "
            "monthly free allowance. Gemini does not report the billed "
            "count, so uses are the queries the response lists."
        ),
    ),
    (PROVIDER_GOOGLE, AIBuiltinToolKind.WEB_FETCH): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source=URL_GOOGLE_PRICING,
        note="Tokens only.",
    ),
}

# Gemini 2.5 and earlier bill one grounded prompt, whatever it searched.
USD_GOOGLE_GROUNDED_PROMPT: Decimal = Decimal("0.035")
TUPLE_GOOGLE_PER_PROMPT_MODEL_PREFIXES: tuple[str, ...] = (
    "gemini-2.",
    "gemini-1.",
)


def builtin_tool_fee(
    str_provider: str, kind: AIBuiltinToolKind, str_model: str | None = None
) -> AIBuiltinToolFee | None:
    """
    The fee for one use of a built-in tool on a provider.

    Args:
        str_provider: The pricing provider (`anthropic`, `openai`, `google`,
            `bedrock`).
        kind: The built-in tool.
        str_model: The model, which decides the rate on Gemini.

    Returns:
        The fee, or None when no price is on record.
    """
    fee: AIBuiltinToolFee | None = DICT_BUILTIN_TOOL_FEES.get(
        (str_provider.strip().lower(), kind)
    )
    if (
        fee is not None
        and str_provider.strip().lower() == PROVIDER_GOOGLE
        and kind == AIBuiltinToolKind.WEB_SEARCH
        and (str_model or "")
        .strip()
        .lower()
        .startswith(TUPLE_GOOGLE_PER_PROMPT_MODEL_PREFIXES)
    ):
        # Early return with the per-prompt rate of the older models.
        return AIBuiltinToolFee(
            usd_per_use=USD_GOOGLE_GROUNDED_PROMPT,
            source=fee.source,
            note="$35 per 1,000 grounded prompts; one use per grounded answer.",
        )
    # Normal return with the fee, or None.
    return fee


def uses_metadata(dict_uses: Mapping[str, int]) -> dict[str, int]:
    """A call's use counts as result-summary metadata."""
    # Normal return with one key per used kind.
    return {
        f"{BUILTIN_TOOL_USES_METADATA_PREFIX}{str_kind}": int_count
        for str_kind, int_count in dict_uses.items()
        if int_count > 0
    }


def uses_from_metadata(dict_metadata: Mapping[str, Any] | None) -> dict[str, int]:
    """The use counts a call's result-summary metadata carries."""
    dict_uses: dict[str, int] = {}
    # Loop over the metadata, keeping the use counts.
    for str_key, value in (dict_metadata or {}).items():
        if (
            isinstance(str_key, str)
            and str_key.startswith(BUILTIN_TOOL_USES_METADATA_PREFIX)
            and isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
        ):
            dict_uses[str_key[len(BUILTIN_TOOL_USES_METADATA_PREFIX) :]] = value
    # Normal return with the counts.
    return dict_uses


def builtin_tool_cost(
    str_provider: str, str_model: str | None, dict_uses: Mapping[str, int]
) -> tuple[Decimal | None, tuple[str, ...]]:
    """
    Prices a call's built-in tool uses.

    Args:
        str_provider: The pricing provider.
        str_model: The model the call went to.
        dict_uses: Uses by kind name.

    Returns:
        (fee in USD, the kinds with no price on record). The fee is None
        when nothing was used or no used kind has a price.
    """
    usd_total: Decimal | None = None
    list_unpriced: list[str] = []
    # Loop over the used kinds, pricing each.
    for str_kind, int_count in dict_uses.items():
        try:
            kind: AIBuiltinToolKind = AIBuiltinToolKind(str_kind)
        except ValueError:
            list_unpriced.append(str_kind)
            continue
        fee: AIBuiltinToolFee | None = builtin_tool_fee(str_provider, kind, str_model)
        if fee is None:
            list_unpriced.append(str_kind)
            continue
        usd_total = (usd_total or Decimal("0")) + fee.usd_per_use * int_count
    # Normal return with the fee and what could not be priced.
    return usd_total, tuple(list_unpriced)


def kinds_of(tools: Iterable[AIBuiltinTool]) -> tuple[AIBuiltinToolKind, ...]:
    """The kinds of a tool list, in order."""
    # Normal return with the kinds.
    return tuple(tool.kind for tool in tools)
