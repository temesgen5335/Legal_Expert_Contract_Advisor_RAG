"""Provider-agnostic construction of the chat model and embeddings this RAG pipeline uses.

The pipeline was hard-wired to OpenAI in two places: a module-level
`ChatOpenAI(model_name="gpt-3.5-turbo")` and a bare `OpenAIEmbeddings()`. Both are now
resolved from configuration, so the same code runs against Groq, Gemini, Cerebras,
OpenRouter, GitHub Models, Qwen, Anthropic, a local Ollama/vLLM server, or OpenAI.

The provider table and the admission rule are adapted from
`personalAgent/src/agentkit/llm/chain.py`:

  * **Descriptors are data, not code.** Adding a provider is one row; adding a *key* is
    nothing at all -- the provider joins the chain on its own.
  * **A provider joins when its credential is present.** Nothing else is required.
  * **`LLM_PROVIDER` orders, it does not admit.** It moves a provider to the front of
    the order; it cannot conjure one whose key is missing.
  * **Nothing here imports a provider SDK at module scope**, so this module loads (and
    its table can be inspected and tested) with no SDK installed at all.

Two things differ from agentkit on purpose:

1. **These resolve to LangChain objects**, because that is what
   `ConversationalRetrievalChain` and `ragas.evaluate(llm=..., embeddings=...)` accept.
   agentkit's backends speak its own `ChatRequest`/`ChatResult` IR, which is the right
   shape for an agent loop and the wrong shape here.

2. **Chat and embeddings have separate tables.** Most chat providers serve no embedding
   endpoint at all -- Groq, Cerebras, OpenRouter, GitHub Models and Anthropic do not --
   so treating "the provider" as one choice would silently break retrieval. Embeddings
   fall back to a local sentence-transformers model, which needs no key and no network.

We resolve a single chat model rather than a failover chain because
`ConversationalRetrievalChain.from_llm` requires a `BaseLanguageModel`, and LangChain's
`.with_fallbacks()` returns a `Runnable` that is not one. The full ordered candidate list
is still reported, so a diagnostic can show what else was available.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from types import SimpleNamespace

# --- configuration -----------------------------------------------------------------


def settings_from_env(**overrides):
    """Build a settings object from the environment, agentkit's documented idiom.

    Every lookup below is a `getattr` against this object, so a pydantic `Settings`, a
    dataclass or an `argparse.Namespace` works just as well as this.
    """
    values = {key.lower(): value for key, value in os.environ.items()}
    values.update({key.lower(): value for key, value in overrides.items()})
    return SimpleNamespace(**values)


def _get(settings, field_name: str) -> str:
    return (getattr(settings, field_name, "") or "").strip()


# --- provider table ----------------------------------------------------------------


@dataclass(frozen=True)
class ChatProvider:
    """How to reach one chat provider, and where its settings live."""

    name: str
    key_field: str
    model_field: str
    base_url: str | None = None
    kind: str = "openai"          # "openai" (OpenAI-compatible) | "anthropic"
    default_model: str = ""
    base_url_field: str = ""      # for self-hosted / custom endpoints
    requires_key: bool = True     # local servers usually need none


# Model slugs are defaults, not commitments: every row is overridable by its
# `*_MODEL` variable. Where a provider offers a rolling alias we prefer it -- a pinned
# slug that gets retired takes the whole provider down, which is the more expensive
# failure for a best-effort chain.
CHAT_PROVIDERS: tuple[ChatProvider, ...] = (
    ChatProvider("groq", "groq_api_key", "groq_model",
                 "https://api.groq.com/openai/v1",
                 default_model="openai/gpt-oss-20b"),
    ChatProvider("cerebras", "cerebras_api_key", "cerebras_model",
                 "https://api.cerebras.ai/v1",
                 default_model="llama-3.3-70b"),
    ChatProvider("gemini", "gemini_api_key", "gemini_model",
                 "https://generativelanguage.googleapis.com/v1beta/openai/",
                 default_model="gemini-flash-latest"),
    ChatProvider("github", "github_models_token", "github_models_model",
                 "https://models.github.ai/inference",
                 default_model="openai/gpt-4o-mini"),
    ChatProvider("openrouter", "openrouter_api_key", "openrouter_model",
                 "https://openrouter.ai/api/v1",
                 default_model="openai/gpt-oss-20b:free"),
    ChatProvider("qwen", "qwen_api_key", "qwen_model",
                 "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                 default_model="qwen-plus"),
    ChatProvider("custom", "custom_llm_api_key", "custom_llm_model",
                 None, base_url_field="custom_llm_base_url", requires_key=False),
    ChatProvider("openai", "openai_api_key", "openai_model",
                 None, default_model="gpt-4o-mini"),
    ChatProvider("anthropic", "anthropic_api_key", "anthropic_model",
                 None, kind="anthropic", default_model="claude-sonnet-5"),
)

# Free and fast first, so reaching a paid key is a deliberate escalation rather than a
# surprise on the bill. This orders; admission is by credential.
DEFAULT_ORDER = ("groq", "cerebras", "gemini", "github", "openrouter", "qwen",
                 "custom", "openai", "anthropic")


@dataclass
class Resolution:
    """What was chosen, what was skipped, and why.

    "No provider configured" and "no GROQ_API_KEY" are the same symptom with very
    different fixes, so the reason travels with the result.
    """

    chosen: tuple | None = None                      # (name, model)
    candidates: list[tuple[str, str]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def render(self) -> str:
        lines = []
        if self.chosen:
            lines.append(f"using {self.chosen[0]}/{self.chosen[1]}")
        else:
            lines.append("no usable provider")
        others = [f"{n}/{m}" for n, m in self.candidates[1:]]
        if others:
            lines.append("  also available: " + ", ".join(others))
        lines += [f"  skipped {name}: {why}" for name, why in self.skipped]
        return "\n".join(lines)


def resolve_chat(settings, *, providers=CHAT_PROVIDERS, order=DEFAULT_ORDER) -> Resolution:
    """Work out which chat providers are usable, best first. Constructs nothing.

    Kept separate from `build_chat_model` so the table's logic is testable with no SDK
    installed and no network -- which is also how you get a useful diagnostic out of a
    machine where the call itself would fail.
    """
    by_name = {p.name: p for p in providers}
    preferred = _get(settings, "llm_provider").lower()
    sequence = ([preferred] if preferred in by_name else []) + \
               [n for n in order if n != preferred]

    out = Resolution()
    if preferred and preferred not in by_name:
        out.skipped.append((preferred, "unknown provider name in LLM_PROVIDER"))

    for name in sequence:
        spec = by_name.get(name)
        if spec is None:
            continue

        base_url = spec.base_url
        if spec.base_url_field:
            base_url = _get(settings, spec.base_url_field) or None
            if not base_url:
                out.skipped.append((name, f"no {spec.base_url_field} set"))
                continue

        api_key = _get(settings, spec.key_field)
        if spec.requires_key and not api_key:
            out.skipped.append((name, f"no {spec.key_field}"))
            continue

        model = _get(settings, spec.model_field) or spec.default_model
        if not model:
            out.skipped.append((name, f"no {spec.model_field} and no default"))
            continue

        out.candidates.append((name, model))

    if out.candidates:
        out.chosen = out.candidates[0]
    return out


def build_chat_model(settings=None, *, temperature: float = 0.0, resolution=None,
                     **model_kwargs):
    """Return a LangChain chat model for the best available provider.

    Raises RuntimeError listing every skip reason if nothing is configured -- an empty
    chain should explain itself rather than surface later as an auth error.

    `model_kwargs` pass straight through to the underlying chat class, so a caller can ask
    for `streaming=True` and `callbacks=[...]` (how the Flask app streams answer tokens to
    the browser) without this function needing to know what those mean.
    """
    settings = settings if settings is not None else settings_from_env()
    resolution = resolution or resolve_chat(settings)
    if not resolution.chosen:
        raise RuntimeError(
            "no LLM provider is configured.\n" + resolution.render()
            + "\n\nSet any one provider key (e.g. GROQ_API_KEY, GEMINI_API_KEY, "
              "OPENAI_API_KEY, ANTHROPIC_API_KEY), or point CUSTOM_LLM_BASE_URL at a "
              "local OpenAI-compatible server such as Ollama."
        )

    name, model = resolution.chosen
    spec = {p.name: p for p in CHAT_PROVIDERS}[name]
    api_key = _get(settings, spec.key_field) or "not-needed"

    # Imported here, not at module scope, so this file loads with no SDK present.
    if spec.kind == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise RuntimeError(
                "the anthropic provider needs `pip install langchain-anthropic`. Every "
                "other provider in the table is OpenAI-compatible and needs nothing "
                "extra."
            ) from exc

        return ChatAnthropic(model=model, api_key=api_key, temperature=temperature,
                             **model_kwargs)

    from langchain_openai import ChatOpenAI

    base_url = spec.base_url
    if spec.base_url_field:
        base_url = _get(settings, spec.base_url_field) or None

    return ChatOpenAI(model=model, api_key=api_key, base_url=base_url,
                      temperature=temperature, **model_kwargs)


# --- embeddings --------------------------------------------------------------------
# A separate table, because serving chat does not imply serving embeddings. Groq,
# Cerebras, OpenRouter, GitHub Models and Anthropic have no embedding endpoint, so they
# are absent here by design rather than by omission.


@dataclass(frozen=True)
class EmbeddingProvider:
    name: str
    key_field: str
    model_field: str
    base_url: str | None = None
    default_model: str = ""
    base_url_field: str = ""
    requires_key: bool = True
    kind: str = "openai"          # "openai" (OpenAI-compatible /embeddings) | "local"


EMBEDDING_PROVIDERS: tuple[EmbeddingProvider, ...] = (
    EmbeddingProvider("openai", "openai_api_key", "openai_embed_model",
                      None, default_model="text-embedding-3-small"),
    EmbeddingProvider("gemini", "gemini_api_key", "gemini_embed_model",
                      "https://generativelanguage.googleapis.com/v1beta/openai/",
                      default_model="text-embedding-004"),
    # Ollama, vLLM and LiteLLM all expose an OpenAI-shaped /embeddings route.
    EmbeddingProvider("custom", "custom_llm_api_key", "custom_embed_model",
                      None, default_model="nomic-embed-text",
                      base_url_field="custom_llm_base_url", requires_key=False),
    # The universal floor: runs on the machine, needs no key and no network. This is what
    # makes the pipeline runnable with zero credentials.
    EmbeddingProvider("local", "", "local_embed_model",
                      None, default_model="sentence-transformers/all-MiniLM-L6-v2",
                      requires_key=False, kind="local"),
)

EMBEDDING_ORDER = ("openai", "gemini", "custom", "local")


def resolve_embeddings(settings, *, providers=EMBEDDING_PROVIDERS,
                       order=EMBEDDING_ORDER) -> Resolution:
    """Same admission rule as chat, over the embedding-capable table."""
    by_name = {p.name: p for p in providers}
    preferred = _get(settings, "embeddings_provider").lower()
    sequence = ([preferred] if preferred in by_name else []) + \
               [n for n in order if n != preferred]

    out = Resolution()
    if preferred and preferred not in by_name:
        out.skipped.append((preferred, "unknown provider name in EMBEDDINGS_PROVIDER"))

    for name in sequence:
        spec = by_name.get(name)
        if spec is None:
            continue
        if spec.base_url_field and not _get(settings, spec.base_url_field):
            out.skipped.append((name, f"no {spec.base_url_field} set"))
            continue
        if spec.requires_key and not _get(settings, spec.key_field):
            out.skipped.append((name, f"no {spec.key_field}"))
            continue
        model = _get(settings, spec.model_field) or spec.default_model
        out.candidates.append((name, model))

    if out.candidates:
        out.chosen = out.candidates[0]
    return out


def build_embeddings(settings=None, *, resolution=None):
    """Return a LangChain embeddings object for the best available provider.

    Note the index is only coherent under one embedding model: switching providers
    changes the vector space (and usually the dimension), so an existing store must be
    rebuilt. `configure_retriever` passes `force_recreate=True`, which does that.
    """
    settings = settings if settings is not None else settings_from_env()
    resolution = resolution or resolve_embeddings(settings)
    if not resolution.chosen:                      # `local` needs nothing, so this is
        raise RuntimeError(                        # near-unreachable -- but say why.
            "no embedding provider is configured.\n" + resolution.render()
        )

    name, model = resolution.chosen
    spec = {p.name: p for p in EMBEDDING_PROVIDERS}[name]

    if spec.kind == "local":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:                 # pragma: no cover
            raise RuntimeError(
                "the local embedding fallback needs `pip install langchain-huggingface "
                "sentence-transformers`, or set an embedding provider key "
                "(OPENAI_API_KEY / GEMINI_API_KEY) or CUSTOM_LLM_BASE_URL."
            ) from exc
        return HuggingFaceEmbeddings(model_name=model)

    from langchain_openai import OpenAIEmbeddings

    base_url = spec.base_url
    if spec.base_url_field:
        base_url = _get(settings, spec.base_url_field) or None

    return OpenAIEmbeddings(
        model=model,
        api_key=_get(settings, spec.key_field) or "not-needed",
        base_url=base_url,
        # Non-OpenAI endpoints reject OpenAI's tokenised batch encoding.
        check_embedding_ctx_length=(name == "openai"),
    )


def describe(settings=None) -> str:
    """A one-call diagnostic: which chat and embedding provider would be used, and why
    the others would not. Constructs nothing, so it is safe with no SDK installed."""
    settings = settings if settings is not None else settings_from_env()
    return ("chat:\n" + resolve_chat(settings).render()
            + "\n\nembeddings:\n" + resolve_embeddings(settings).render())


if __name__ == "__main__":
    print(describe())
