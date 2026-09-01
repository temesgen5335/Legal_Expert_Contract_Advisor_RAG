"""Provider-agnostic construction of the chat model and embeddings this RAG pipeline uses.

**Chat routing is delegated to the standalone agentkit** at
`personalAgent/src/agentkit` (`agentkit.llm.build_chain`) -- the reusable, separately
tested source of truth for the provider table, credential-based admission, and ordering.
This file no longer keeps its own copy of that table; it asks agentkit which provider
wins, then wraps the chosen one in the LangChain object the rest of the pipeline needs.

Why wrap rather than call agentkit directly: `ConversationalRetrievalChain.from_llm` and
`ragas.evaluate(llm=...)` require a LangChain `BaseLanguageModel`, and the Flask app
streams tokens through LangChain's `ChatOpenAI(streaming=True, callbacks=...)`. agentkit's
backends speak its own non-streaming `ChatRequest`/`ChatResult` IR -- the right shape for
an agent tool-loop, the wrong shape here -- so we take agentkit's *routing decision*
(provider name + model + base URL + key) and construct the matching LangChain client.

Making agentkit importable: it is imported normally if installed; otherwise `AGENTKIT_SRC`
(default `/Users/temesgeng/repos/personalAgent/src`) is put on `sys.path`. Set that env
var, or `pip install -e` the personalAgent repo, to point at agentkit elsewhere.

**Embeddings stay local to this file.** agentkit is chat-only, and most chat providers
serve no embedding endpoint (Groq, Cerebras, OpenRouter, GitHub Models, Anthropic), so a
separate table resolves embeddings and falls back to a local sentence-transformers model
that needs no key and no network.
"""

from __future__ import annotations

import os
import sys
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


# --- agentkit (chat routing) -------------------------------------------------------
# The chat provider table, admission rule and ordering live in agentkit, not here.


def _agentkit_llm():
    """Import and return `agentkit.llm`, adding AGENTKIT_SRC to sys.path if needed.

    Imported lazily (not at module scope) so this file still loads for the embeddings
    path and the tests when agentkit is absent -- the error only fires when a chat model
    is actually requested.
    """
    try:
        import agentkit.llm as ak
    except ImportError:
        src = os.environ.get("AGENTKIT_SRC", "/Users/temesgeng/repos/personalAgent/src")
        if src and os.path.isdir(os.path.join(src, "agentkit")) and src not in sys.path:
            sys.path.insert(0, src)
        try:
            import agentkit.llm as ak
        except ImportError as exc:  # pragma: no cover - environment-specific
            raise RuntimeError(
                "agentkit is required for LLM routing but could not be imported. "
                "`pip install -e` the personalAgent repo, or set AGENTKIT_SRC to the "
                f"directory containing the `agentkit` package (tried {src!r}).\n{exc}"
            ) from exc
    return ak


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


def resolve_chat(settings) -> Resolution:
    """Ask agentkit which chat providers are usable, best first. Constructs no client.

    A thin adapter over `agentkit.llm.build_chain`: the chain reports the ordered,
    admitted backends and the skip reasons, which map straight onto our `Resolution` so
    `describe()` and the eval's pre-flight keep working unchanged.
    """
    ak = _agentkit_llm()
    report = ak.build_chain(settings, report=True)

    out = Resolution()
    out.skipped = list(report.skipped)
    out.candidates = [(b.name, b.model) for b in report.backends]
    if out.candidates:
        out.chosen = out.candidates[0]
    return out


def build_chat_model(settings=None, *, temperature: float = 0.0, **model_kwargs):
    """Return a LangChain chat model for the provider agentkit routes to.

    agentkit decides *which* provider and model win; this constructs the matching
    LangChain client (so `ConversationalRetrievalChain`/`ragas` get a `BaseLanguageModel`
    and the app can stream). `model_kwargs` pass straight through -- e.g. `streaming=True`
    and `callbacks=[...]` for the Flask app's token streaming.
    """
    settings = settings if settings is not None else settings_from_env()
    ak = _agentkit_llm()
    report = ak.build_chain(settings, report=True)
    if not report.backends:
        raise RuntimeError(
            "no LLM provider is configured.\n" + str(report)
            + "\n\nSet any one provider key (e.g. GROQ_API_KEY, GEMINI_API_KEY, "
              "OPENAI_API_KEY, ANTHROPIC_API_KEY), or point CUSTOM_LLM_BASE_URL at a "
              "local OpenAI-compatible server such as Ollama."
        )

    backend = report.backends[0]
    # The backend resolved these already; mirror the exact key/URL into the LangChain
    # client. `name` may be "openrouter:<model>" under free fan-out -> strip to the base.
    base_name = backend.name.split(":")[0]
    spec = {p.name: p for p in ak.DEFAULT_PROVIDERS}.get(base_name)
    kind = spec.kind if spec else "openai"
    api_key = getattr(backend, "_api_key", None) or (
        _get(settings, spec.key_field) if spec and spec.key_field else "") or "not-needed"
    base_url = getattr(backend, "_base_url", None) or (spec.base_url if spec else None)
    model = backend.model

    if kind == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise RuntimeError(
                "the anthropic provider needs `pip install langchain-anthropic`. Every "
                "other provider agentkit routes to is OpenAI-compatible and needs "
                "nothing extra."
            ) from exc
        return ChatAnthropic(model=model, api_key=api_key, temperature=temperature,
                             **model_kwargs)

    from langchain_openai import ChatOpenAI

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
