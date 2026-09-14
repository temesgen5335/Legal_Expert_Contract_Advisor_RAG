"""Tests for provider resolution in scripts/providers.py.

Chat routing is delegated to the standalone agentkit (agentkit.llm.build_chain); these
tests check that our thin adapter maps agentkit's decision onto `Resolution` correctly,
and that embeddings still resolve locally (agentkit is chat-only). They construct no
client and import no provider SDK -- agentkit builds its backends lazily -- so they run
with no keys and no network. The chat tests skip if agentkit is not importable.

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
    EMBEDDING_PROVIDERS,
    describe,
    resolve_chat,
    resolve_embeddings,
)

# Chat routing needs agentkit. Detect once; the chat tests below no-op if it is absent so
# the embeddings tests still run on a machine without it.
try:
    from scripts.providers import _agentkit_llm

    _agentkit_llm()
    AGENTKIT = True
except Exception:  # noqa: BLE001
    AGENTKIT = False


# --- chat routing (delegated to agentkit) ------------------------------------------

def test_a_provider_joins_when_its_key_is_present():
    if not AGENTKIT:
        return
    resolution = resolve_chat(SimpleNamespace(groq_api_key="gsk_x"))
    assert resolution.chosen == ("groq", "openai/gpt-oss-20b")


def test_nothing_configured_yields_no_chat_provider_and_says_why():
    if not AGENTKIT:
        return
    resolution = resolve_chat(SimpleNamespace())
    assert resolution.chosen is None
    reasons = dict(resolution.skipped)
    assert reasons["openai"] == "no openai_api_key"
    assert reasons["custom"] == "no custom_llm_base_url set"


def test_llm_provider_orders_but_cannot_admit():
    """The rule worth protecting: a preference cannot conjure a missing credential."""
    if not AGENTKIT:
        return
    resolution = resolve_chat(
        SimpleNamespace(groq_api_key="gsk_x", llm_provider="anthropic")
    )
    assert resolution.chosen == ("groq", "openai/gpt-oss-20b")
    assert ("anthropic", "no anthropic_api_key") in resolution.skipped


def test_llm_provider_promotes_a_configured_provider():
    if not AGENTKIT:
        return
    resolution = resolve_chat(
        SimpleNamespace(groq_api_key="gsk_x", openai_api_key="sk_y",
                        llm_provider="openai")
    )
    assert resolution.chosen[0] == "openai"
    assert resolution.candidates[1][0] == "groq"        # still available, just second


def test_unknown_preference_does_not_break_admission():
    """An unknown LLM_PROVIDER must not stop a keyed provider from winning."""
    if not AGENTKIT:
        return
    resolution = resolve_chat(
        SimpleNamespace(groq_api_key="gsk_x", llm_provider="nope")
    )
    assert resolution.chosen[0] == "groq"


def test_a_local_server_needs_no_key():
    if not AGENTKIT:
        return
    resolution = resolve_chat(
        SimpleNamespace(custom_llm_base_url="http://localhost:11434/v1",
                        custom_llm_model="llama3.2")
    )
    assert resolution.chosen == ("custom", "llama3.2")


def test_model_override_beats_the_default():
    if not AGENTKIT:
        return
    resolution = resolve_chat(
        SimpleNamespace(gemini_api_key="g", gemini_model="gemini-2.5-pro")
    )
    assert resolution.chosen == ("gemini", "gemini-2.5-pro")


def test_describe_runs_with_no_configuration_at_all():
    """A diagnostic that needs a working setup to run is useless when you need it."""
    if not AGENTKIT:
        return
    text = describe(SimpleNamespace())
    assert "chat:" in text and "embeddings:" in text


# --- embeddings (resolved locally in this repo) ------------------------------------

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
