"""A local chat model loaded with transformers."""

import logging

logger = logging.getLogger(__name__)


class LocalModel:
    """
    A Hugging Face chat model. An image-text checkpoint takes images in the
    messages (`{"type": "image", "image": <path>}` blocks); any other checkpoint
    is loaded as a text-only model and supports_vision is False.

    The model is loaded on the first generate() or an explicit load().
    """

    def __init__(self, name, device="auto", max_new_tokens=256, temperature=0.0, enable_thinking=False):
        self.name = name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.enable_thinking = enable_thinking
        self.supports_vision = None
        self._model = None
        self._processor = None

    def load(self):
        if self._model is not None:
            return
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoProcessor,
            AutoTokenizer,
        )

        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading %s on %s", self.name, self.device)
        try:
            model = AutoModelForImageTextToText.from_pretrained(self.name, dtype=torch.bfloat16)
            self._processor = AutoProcessor.from_pretrained(self.name)
            self.supports_vision = True
        except ValueError:
            # Not an image-text architecture.
            model = AutoModelForCausalLM.from_pretrained(self.name, dtype=torch.bfloat16)
            self._processor = AutoTokenizer.from_pretrained(self.name)
            self.supports_vision = False
        self._model = model.to(self.device).eval()

    def generate(self, messages):
        """Return the model's reply to chat messages, without the prompt."""
        self.load()
        import torch

        if self.supports_vision:
            from qwen_vl_utils import process_vision_info

            messages = [_as_blocks(message) for message in messages]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking)
            images, videos = process_vision_info(messages)
            inputs = self._processor(text=[text], images=images, videos=videos, return_tensors="pt")
            tokenizer = self._processor.tokenizer
        else:
            messages = [_as_text(message) for message in messages]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking)
            inputs = self._processor([text], return_tensors="pt")
            tokenizer = self._processor
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        sampling = {"do_sample": True, "temperature": self.temperature} if self.temperature > 0 else {"do_sample": False}
        with torch.inference_mode():
            output = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                          pad_token_id=tokenizer.pad_token_id, **sampling)
        prompt_length = inputs["input_ids"].shape[1]
        return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip()


def _as_blocks(message):
    """Message content as a list of typed blocks, which image-text processors expect."""
    content = message["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    return {"role": message["role"], "content": content}


def _as_text(message):
    """Message content as one string; image blocks are dropped."""
    content = message["content"]
    if not isinstance(content, str):
        content = "\n".join(block["text"] for block in content if block["type"] == "text")
    return {"role": message["role"], "content": content}
