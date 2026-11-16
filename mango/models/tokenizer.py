"""Tokenizer and chat-template handling for model requests."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerBase

ChatMessage = Mapping[str, str]


class Tokenizer:
    """Small runtime wrapper that makes chat formatting explicit."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        trust_remote_code: bool = True,
    ) -> Tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            use_fast=True,
        )
        return cls(tokenizer)

    @property
    def eos_token_id(self) -> int | None:
        return self._tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> int | None:
        return self._tokenizer.pad_token_id

    @property
    def chat_template(self) -> str | list[dict[str, Any]] | None:
        return self._tokenizer.chat_template

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode(
            token_ids, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False
        )

    def apply_chat_template(
        self,
        messages: Iterable[ChatMessage],
        *,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        **template_kwargs: Any,
    ) -> str | list[int]:
        if self.chat_template is None:
            raise ValueError("model tokenizer does not define a chat template")
        return self._tokenizer.apply_chat_template(
            list(messages),
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **template_kwargs,
        )

    def encode_chat(
        self, messages: Iterable[ChatMessage], **template_kwargs: Any
    ) -> list[int]:
        rendered = self.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **template_kwargs
        )
        assert isinstance(rendered, str)
        return self.encode(rendered, add_special_tokens=False)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._tokenizer(*args, **kwargs)
