"""Tests for the provider table in scripts/providers.py.

These construct nothing and import no provider SDK -- that is the point. The table's
admission and ordering rules are the part that decides which model runs, so they should
be checkable on a machine with no keys, no SDKs and no network.

Run directly:      python tests/test_providers.py
Or under pytest:   pytest tests/test_providers.py
"""

import pathlib
import sys
from types import SimpleNamespace

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.providers import (
    CHAT_PROVIDERS,
    DEFAULT_ORDER,
    EMBEDDING_PROVIDERS,
    describe,
    resolve_chat,
    resolve_embeddings,
)


def test_a_provider_joins_when_its_key_is_present():
    resolution = resolve_chat(SimpleNamespace(groq_api_key="gsk_x"))
    assert resolution.chosen == ("groq", "openai/gpt-oss-20b")


def test_nothing_configured_yields_no_chat_provider_and_says_why():
    resolution = resolve_chat(SimpleNamespace())
    assert resolution.chosen is None
    reasons = dict(resolution.skipped)
    assert reasons["openai"] == "no openai_api_key"
    assert reasons["custom"] == "no custom_llm_base_url set"


def test_llm_provider_orders_but_cannot_admit():
    """The rule worth protecting: a preference cannot conjure a missing credential."""
    resolution = resolve_chat(
        SimpleNamespace(groq_api_key="gsk_x", llm_provider="anthropic")
    )
    assert resolution.chosen == ("groq", "openai/gpt-oss-20b")
    assert ("anthropic", "no anthropic_api_key") in resolution.skipped


def test_llm_provider_promotes_a_configured_provider():
    resolution = resolve_chat(
        SimpleNamespace(groq_api_key="gsk_x", openai_api_key="sk_y",
                        llm_provider="openai")
    )
    assert resolution.chosen[0] == "openai"
    assert resolution.candidates[1][0] == "groq"        # still available, just second


def test_unknown_preference_is_reported_not_silently_dropped():
    resolution = resolve_chat(
        SimpleNamespace(groq_api_key="gsk_x", llm_provider="nope")
    )
    assert resolution.chosen[0] == "groq"
    assert ("nope", "unknown provider name in LLM_PROVIDER") in resolution.skipped


def test_a_local_server_needs_no_key():
    resolution = resolve_chat(
        SimpleNamespace(custom_llm_base_url="http://localhost:11434/v1",
                        custom_llm_model="llama3.2")
    )
    assert resolution.chosen == ("custom", "llama3.2")


def test_model_override_beats_the_default():
    resolution = resolve_chat(
        SimpleNamespace(gemini_api_key="g", gemini_model="gemini-2.5-pro")
    )
    assert resolution.chosen == ("gemini", "gemini-2.5-pro")


def test_embeddings_always_resolve_because_local_needs_nothing():
    """The floor that makes the pipeline runnable with zero credentials."""
    resolution = resolve_embeddings(SimpleNamespace())
    assert resolution.chosen is not None
    assert resolution.chosen[0] == "local"


def test_chat_only_providers_are_absent_from_the_embedding_table():
    """Groq, Cerebras, OpenRouter, GitHub Models and Anthropic serve no embeddings.

    Listing them would resolve to a provider that 404s on /embeddings, which surfaces as
    a broken index rather than a configuration error.
    """
    embedding_names = {p.name for p in EMBEDDING_PROVIDERS}
    for name in ("groq", "cerebras", "openrouter", "github", "anthropic", "qwen"):
        assert name not in embedding_names, name


def test_every_ordered_name_exists_in_the_table():
    """A typo in DEFAULT_ORDER would silently drop a provider."""
    known = {p.name for p in CHAT_PROVIDERS}
    assert set(DEFAULT_ORDER) == known


def test_every_provider_has_a_reachable_model():
    """Each row must yield a model from its default or require an explicit one."""
    for spec in CHAT_PROVIDERS:
        if spec.name == "custom":
            continue                       # model comes from CUSTOM_LLM_MODEL
        assert spec.default_model, spec.name


def test_describe_runs_with_no_configuration_at_all():
    """A diagnostic that needs a working setup to run is useless when you need it."""
    text = describe(SimpleNamespace())
    assert "chat:" in text and "embeddings:" in text


if __name__ == "__main__":
    failures = 0
    for name, case in sorted(globals().items()):
        if not name.startswith("test_") or not callable(case):
            continue
        try:
            case()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001 - a tiny standalone runner
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{'all tests passed' if not failures else f'{failures} failure(s)'}")
    sys.exit(1 if failures else 0)
