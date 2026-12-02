"""Local generative-model layer."""

from backend.llm.client import (
    ChatMessage,
    LLMResult,
    LLMUnavailable,
    LocalLLM,
    OpenAICompatLLM,
    SimulatedLLM,
    build_llm,
)
from backend.llm.extract import EvidenceExtractor
from backend.llm.renderer import AnswerRenderer, RenderResult, template_render
from backend.llm.state_reducer import (
    StateReducer,
    build_reducer_messages,
    parse_operations,
    rebuild_state_from_segments,
)
from backend.llm.warmer import PrefixWarmer

__all__ = [
    "AnswerRenderer",
    "ChatMessage",
    "EvidenceExtractor",
    "LLMResult",
    "LLMUnavailable",
    "LocalLLM",
    "OpenAICompatLLM",
    "PrefixWarmer",
    "RenderResult",
    "SimulatedLLM",
    "StateReducer",
    "build_llm",
    "build_reducer_messages",
    "parse_operations",
    "rebuild_state_from_segments",
    "template_render",
]
