"""
The HTTP package each provider SDK is built on.

The openai SDK moved from `httpx` to `httpx2`, an API-compatible fork, at
3.0.0; the anthropic SDK at 1.0.0 and google-genai at 3.0.0 did the same.
Both packages install side by side under their own import names. Code that
hands an HTTP type to an SDK, such as `cast_to=Response`, must use the
package that SDK is built on.
"""

from __future__ import annotations

import importlib
from types import ModuleType

import httpx

# The first openai major version built on httpx2.
INT_OPENAI_HTTPX2_MAJOR: int = 3


def _http_modules() -> tuple[ModuleType, ...]:
    """httpx, and httpx2 when an SDK installed it."""
    try:
        import httpx2
    except ImportError:
        # Early return: no SDK here is built on httpx2.
        return (httpx,)
    # Normal return with both packages.
    return (httpx, httpx2)


# Error classes from both packages, for `except` and `isinstance` on errors
# an SDK raises unwrapped. httpx2's classes do not subclass httpx's.
TUPLE_HTTP_TIMEOUT_ERRORS: tuple[type[BaseException], ...] = tuple(
    module.TimeoutException for module in _http_modules()
)
TUPLE_HTTP_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = tuple(
    module.TransportError for module in _http_modules()
)
TUPLE_HTTP_STATUS_ERRORS: tuple[type[BaseException], ...] = tuple(
    module.HTTPStatusError for module in _http_modules()
)


def openai_http_module() -> ModuleType:
    """
    The `httpx2` module when the installed openai SDK is built on it,
    otherwise `httpx`.

    Raises:
        ImportError: The openai SDK is not installed.
    """
    import openai

    str_major: str = str(getattr(openai, "__version__", "0")).split(".")[0]
    int_major: int = int(str_major) if str_major.isdigit() else 0
    # Normal return with the SDK's own HTTP package.
    return importlib.import_module(
        "httpx2" if int_major >= INT_OPENAI_HTTPX2_MAJOR else "httpx"
    )
