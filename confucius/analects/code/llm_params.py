# Copyright (c) Meta Platforms, Inc. and affiliates.
from ...core.chat_models.bedrock.api.invoke_model import anthropic as ant
from ...core.llm_manager.llm_params import LLMParams

CLAUDE_4_5_SONNET_THINKING = LLMParams(
    model="claude-sonnet-4-5",
    initial_max_tokens=16384,
    temperature=0.3,
    top_p=0.7,
    additional_kwargs={
        "thinking": ant.Thinking(
            type=ant.ThinkingType.ENABLED,
            budget_tokens=8192,
        ).dict(),
    },
)

CLAUDE_4_5_OPUS = LLMParams(
    model="claude-opus-4-5",
    initial_max_tokens=16384,
    temperature=0.3,
    top_p=None,
)

GPT5_1_THINKING = LLMParams(
    model="gpt-5.1",
    initial_max_tokens=8192,
    additional_kwargs={
        "thinking": ant.Thinking(
            type=ant.ThinkingType.ENABLED,
            budget_tokens=32768,
        ).dict(),
    },
)

GPT5_2_THINKING = LLMParams(
    model="gpt-5.2",
    initial_max_tokens=8192,
    additional_kwargs={
        "thinking": ant.Thinking(
            type=ant.ThinkingType.ENABLED,
            budget_tokens=32768,
        ).dict(),
    },
)


CLAUDE_4_7_OPUS_THINKING = LLMParams(
    model="claude-opus-4-7",
    initial_max_tokens=16384,
    temperature=1.0,
    top_p=None,
    additional_kwargs={
        "thinking": ant.Thinking(
            type=ant.ThinkingType.ADAPTIVE,
        ).dict(),
        "output_config": {"effort": "high"},
    },
)
