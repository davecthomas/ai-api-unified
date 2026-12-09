# ai_credentials.py
"""
Per-call provider credentials.

By default every engine reads its provider key from the process settings
(OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_GEMINI_API_KEY,
OPENAI_COMPATIBLE_API_KEY). An application serving several users, each
with their own provider accounts, instead hands the factory the keys for
one user on the call that builds that user's client:

    AIFactory.get_ai_completions_client(
        completions_engine="claude",
        model_name="claude-sonnet-5-5",
        api_keys={"anthropic": key_from_the_secret_store},
        credential_id="user-42:v3",
    )

Rules:

- `api_keys` maps a provider name (`openai`, `anthropic`, `google`,
  `openai_compatible`) to that provider's key. A user has at most one key
  per provider.
- When `api_keys` is passed, no client that call builds reads a key from
  the environment. An engine whose provider has no entry fails to build;
  it never falls back to the process key.
- `credential_id` is a caller-chosen, non-secret label for the set of keys
  (a user id plus a key version, say). It is what the library puts where
  it would otherwise assume one set of credentials per process: the
  configured-model check's memo, the fallback cooldown keys, and the
  response cache key. Two calls with different ids share none of them.
  Change the id when a key is rotated.
- The keys themselves are held only on the engine clients, as the
  environment key is. They are not logged, hashed into a cache key, or
  included in an error message, and this object's repr shows provider
  names only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from .ai_provider_exceptions import AiProviderConfigurationError

PROVIDER_OPENAI: str = "openai"
PROVIDER_ANTHROPIC: str = "anthropic"
PROVIDER_GOOGLE: str = "google"
PROVIDER_OPENAI_COMPATIBLE: str = "openai_compatible"
PROVIDER_AZURE_OPENAI: str = "azure_openai"
PROVIDER_AZURE_SPEECH: str = "azure_speech"
PROVIDER_VOYAGE: str = "voyage"
PROVIDER_ELEVENLABS: str = "elevenlabs"
PROVIDER_TYPESAFE: str = "typesafe"
PROVIDER_AWS: str = "aws"
# The Bedrock engine tokens across capabilities; each takes AWS credentials.
TUPLE_AWS_ENGINES: tuple[str, ...] = (
    "bedrock",
    "nova",
    "anthropic",
    "llama",
    "mistral",
    "cohere",
    "ai21",
    "rerank",
    "canvas",
    "titan",
    "nova-canvas",
    "nova-reel",
    "nova-sonic",
)

# Providers a per-call key can be supplied for; the names match the
# `providers` section of models.json.
FROZENSET_CREDENTIAL_PROVIDERS: frozenset[str] = frozenset(
    {
        PROVIDER_OPENAI,
        PROVIDER_ANTHROPIC,
        PROVIDER_GOOGLE,
        PROVIDER_OPENAI_COMPATIBLE,
        PROVIDER_AZURE_OPENAI,
        PROVIDER_AZURE_SPEECH,
        PROVIDER_VOYAGE,
        PROVIDER_ELEVENLABS,
        PROVIDER_TYPESAFE,
        PROVIDER_AWS,
    }
)

# Engine token -> the provider whose key the engine authenticates with.
# An engine absent here (the Bedrock tokens, which use the AWS credential
# chain) cannot be built with per-call keys.
DICT_CREDENTIAL_PROVIDER_BY_ENGINE: dict[str, str] = {
    "openai": PROVIDER_OPENAI,
    "openai-responses": PROVIDER_OPENAI,
    "openai-decisions": PROVIDER_OPENAI,
    "openai-realtime": PROVIDER_OPENAI,
    "claude": PROVIDER_ANTHROPIC,
    "google-gemini": PROVIDER_GOOGLE,
    "google-gemini-decisions": PROVIDER_GOOGLE,
    "openai-compatible": PROVIDER_OPENAI_COMPATIBLE,
    "azure-openai": PROVIDER_AZURE_OPENAI,
    # Engine tokens are shared across capabilities: `openai` and
    # `google-gemini` cover embeddings, images, videos, and voice too.
    "voyage": PROVIDER_VOYAGE,
    "elevenlabs": PROVIDER_ELEVENLABS,
    # The `azure` and `google` engine tokens are the voice engines.
    "azure": PROVIDER_AZURE_SPEECH,
    "google": PROVIDER_GOOGLE,
    "jev": PROVIDER_TYPESAFE,
    **dict.fromkeys(TUPLE_AWS_ENGINES, PROVIDER_AWS),
}

# The settings key that holds each provider's process-wide key.
DICT_KEY_SETTING_BY_PROVIDER: dict[str, str] = {
    PROVIDER_OPENAI: "OPENAI_API_KEY",
    PROVIDER_ANTHROPIC: "ANTHROPIC_API_KEY",
    PROVIDER_GOOGLE: "GOOGLE_GEMINI_API_KEY",
    PROVIDER_OPENAI_COMPATIBLE: "OPENAI_COMPATIBLE_API_KEY",
    PROVIDER_AZURE_OPENAI: "AZURE_OPENAI_API_KEY",
    PROVIDER_AZURE_SPEECH: "MICROSOFT_COGNITIVE_SERVICES_API_KEY",
    PROVIDER_VOYAGE: "VOYAGE_API_KEY",
    PROVIDER_ELEVENLABS: "ELEVEN_LABS_API_KEY",
    PROVIDER_TYPESAFE: "TYPESAFE_API_KEY",
}

# credential_id goes into cache and cooldown keys, so it is kept to a
# short, printable form.
INT_CREDENTIAL_ID_MAX_CHARS: int = 128
_PATTERN_CREDENTIAL_ID: re.Pattern[str] = re.compile(
    rf"^[A-Za-z0-9._:@/-]{{1,{INT_CREDENTIAL_ID_MAX_CHARS}}}$"
)


def credential_provider_for_engine(str_engine: str) -> str | None:
    """The provider whose key an engine token uses, or None."""
    # Normal return with the mapped provider, if any.
    return DICT_CREDENTIAL_PROVIDER_BY_ENGINE.get(str_engine.strip().lower())


def validate_credential_id(credential_id: str) -> str:
    """
    Checks a credential_id and returns it stripped.

    Raises:
        ValueError: Blank, too long, or holding characters outside
            letters, digits, and `._:@/-`.
    """
    str_id: str = str(credential_id or "").strip()
    if not _PATTERN_CREDENTIAL_ID.match(str_id):
        raise ValueError(
            "credential_id must be 1 to "
            f"{INT_CREDENTIAL_ID_MAX_CHARS} characters from letters, digits, "
            "and . _ : @ / -"
        )
    # Normal return with the validated id.
    return str_id


class AIAwsCredentials:
    """
    One caller's AWS credentials for the Bedrock engines, the value of the
    `aws` provider in `api_keys`.

    Its repr names no value, and it cannot be pickled.

    Attributes:
        access_key_id: AWS access key id.
        secret_access_key: AWS secret access key.
        session_token: Optional session token, for temporary credentials.
        region: Optional region; the engine's AWS_REGION applies without it.
    """

    __slots__ = ("access_key_id", "secret_access_key", "session_token", "region")

    def __init__(
        self,
        *,
        access_key_id: str,
        secret_access_key: str,
        session_token: str | None = None,
        region: str | None = None,
    ) -> None:
        """
        Raises:
            ValueError: The access key id or secret access key is blank.
        """
        if (
            not str(access_key_id or "").strip()
            or not str(secret_access_key or "").strip()
        ):
            raise ValueError(
                "AWS credentials need access_key_id and secret_access_key."
            )
        self.access_key_id: str = str(access_key_id).strip()
        self.secret_access_key: str = str(secret_access_key).strip()
        self.session_token: str | None = (
            str(session_token).strip() if session_token else None
        )
        self.region: str | None = str(region).strip() if region else None

    @classmethod
    def from_value(cls, value: Any) -> AIAwsCredentials:
        """
        Accepts an instance or a mapping with access_key_id,
        secret_access_key, and optional session_token and region.

        Raises:
            ValueError: Any other value, or a mapping missing a required key.
        """
        if isinstance(value, AIAwsCredentials):
            # Early return with the instance as given.
            return value
        if isinstance(value, Mapping):
            # Normal return with the mapping's credentials.
            return cls(
                access_key_id=value.get("access_key_id", ""),
                secret_access_key=value.get("secret_access_key", ""),
                session_token=value.get("session_token"),
                region=value.get("region"),
            )
        raise ValueError(
            "The aws entry of api_keys must be AIAwsCredentials or a mapping "
            "with access_key_id and secret_access_key."
        )

    def __repr__(self) -> str:
        # Normal return naming no credential value.
        return f"AIAwsCredentials(region={self.region!r})"

    __str__ = __repr__

    def __reduce__(self) -> str:
        raise TypeError("AIAwsCredentials is not picklable: it holds key material.")


class AICredentials:
    """
    One caller's provider keys and the non-secret id that names them.

    Attributes:
        credential_id: The caller's label for this set of keys.
        providers: Names of the providers a key was supplied for.
    """

    __slots__ = ("_credential_id", "_api_keys")

    def __init__(self, *, credential_id: str, api_keys: Mapping[str, Any]) -> None:
        """
        Args:
            credential_id: Non-secret label for this set of keys.
            api_keys: Provider name -> key; blank values are dropped. The
                `aws` value is AIAwsCredentials or a mapping of its fields.

        Raises:
            ValueError: A bad credential_id, an unknown provider name, or an
                unusable `aws` value.
        """
        self._credential_id: str = validate_credential_id(credential_id)
        dict_keys: dict[str, Any] = {}
        # Loop over the supplied keys to normalize names and drop blanks.
        for str_provider, object_key in api_keys.items():
            str_name: str = str(str_provider).strip().lower().replace("-", "_")
            if str_name not in FROZENSET_CREDENTIAL_PROVIDERS:
                raise ValueError(
                    f"api_keys names an unknown provider {str_provider!r}; "
                    f"known: {', '.join(sorted(FROZENSET_CREDENTIAL_PROVIDERS))}."
                )
            if str_name == PROVIDER_AWS:
                if object_key:
                    dict_keys[str_name] = AIAwsCredentials.from_value(object_key)
                continue
            str_value: str = str(object_key or "").strip()
            if str_value:
                dict_keys[str_name] = str_value
        self._api_keys: Mapping[str, Any] = MappingProxyType(dict_keys)

    @property
    def credential_id(self) -> str:
        """The non-secret label for this set of keys."""
        # Normal return with the id.
        return self._credential_id

    @property
    def providers(self) -> frozenset[str]:
        """Providers a key was supplied for."""
        # Normal return with the provider names.
        return frozenset(self._api_keys)

    def key_for_provider(self, str_provider: str) -> Any:
        """The key for one provider (AIAwsCredentials for `aws`), or None."""
        # Normal return with the key, if supplied.
        return self._api_keys.get(str_provider)

    def key_for_engine(self, str_engine: str) -> Any:
        """The key an engine token would use, or None."""
        str_provider: str | None = credential_provider_for_engine(str_engine)
        if str_provider is None:
            # Early return: the engine takes no per-call key.
            return None
        # Normal return with the provider's key, if supplied.
        return self._api_keys.get(str_provider)

    def missing_reason(self, str_engine: str) -> str | None:
        """
        Why an engine cannot be built with these credentials, or None when
        it can. The text names the provider and the credential_id, never a
        key.
        """
        str_provider: str | None = credential_provider_for_engine(str_engine)
        if str_provider is None:
            # Early return: no per-call key exists for this engine.
            return (
                f"engine {str_engine!r} does not take a per-call API key, so it "
                f"cannot be used with credential_id {self._credential_id!r}"
            )
        if str_provider not in self._api_keys:
            # Early return: the caller supplied no key for the provider.
            return (
                f"no API key was supplied for provider {str_provider!r} under "
                f"credential_id {self._credential_id!r}"
            )
        # Normal return: the engine can be built.
        return None

    def require_key_for_engine(self, str_engine: str) -> Any:
        """
        The key an engine token uses: a string, or AIAwsCredentials for a
        Bedrock engine.

        Raises:
            AiProviderConfigurationError: No key was supplied for the
                engine's provider, or the engine takes no per-call key. The
                environment's key is never used in its place.
        """
        str_reason: str | None = self.missing_reason(str_engine)
        if str_reason is not None:
            raise AiProviderConfigurationError(
                f"Cannot build engine {str_engine!r}: {str_reason}. A call made "
                "with per-call keys never uses the environment's key."
            )
        # Normal return with the supplied key.
        return self.key_for_engine(str_engine)

    def __repr__(self) -> str:
        # Normal return naming providers only; a key never appears.
        return (
            f"AICredentials(credential_id={self._credential_id!r}, "
            f"providers={sorted(self._api_keys)!r})"
        )

    __str__ = __repr__

    def __reduce__(self) -> str:
        raise TypeError("AICredentials is not picklable: it holds key material.")


def resolve_credentials(
    api_keys: Mapping[str, Any] | None, credential_id: str | None
) -> AICredentials | None:
    """
    The credentials for one factory call, or None when the call uses the
    process settings.

    Args:
        api_keys: Provider name -> key, or None.
        credential_id: The non-secret label for the keys, or None.

    Raises:
        ValueError: `api_keys` without a `credential_id`. The id is what
            keeps one caller's model checks, cooldowns, and cached answers
            apart from another's, so keys are refused without it.
    """
    if api_keys is None:
        # Early return: the environment's keys, as always.
        return None
    if credential_id is None or not str(credential_id).strip():
        raise ValueError(
            "api_keys needs a credential_id: a non-secret label for this set "
            "of keys, which keeps its model checks, cooldowns, and cached "
            "answers apart from every other caller's."
        )
    # Normal return with the call's credentials.
    return AICredentials(credential_id=credential_id, api_keys=api_keys)
