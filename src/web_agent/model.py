"""A local chat model loaded with transformers."""

import logging
import time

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
        from transformers.integrations import sdpa_attention

        if not torch.backends.cuda.is_flash_attention_available():
            # Without flash attention (PyTorch on Windows), grouped-query attention
            # falls back to the math kernel, which holds the whole attention matrix:
            # 10 GiB for an 18k-token page. With the key/value heads repeated,
            # the memory-efficient kernel runs instead.
            sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key: False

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
        """
        Return the model's reply to chat messages, without the prompt, and its
        stats: seconds spent preparing the input (chat template, images,
        tokenizing), until the first new token and generating in total; prompt
        and reply tokens; tokens per second after the first one; peak GPU
        memory.
        """
        self.load()
        import torch

        cuda = str(self.device).startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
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
        prepared = time.perf_counter()

        sampling = {"do_sample": True, "temperature": self.temperature} if self.temperature > 0 else {"do_sample": False}
        first_token = _FirstTokenTimer()
        with torch.inference_mode():
            output = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                          pad_token_id=tokenizer.pad_token_id, streamer=first_token, **sampling)
        done = time.perf_counter()
        prompt_length = inputs["input_ids"].shape[1]
        reply_tokens = output.shape[1] - prompt_length
        decoding = done - first_token.time if first_token.time else 0
        stats = {
            "preprocess_s": prepared - start,
            "first_token_s": first_token.time - prepared if first_token.time else None,
            "generate_s": done - prepared,
            "prompt_tokens": prompt_length,
            "reply_tokens": reply_tokens,
            "tokens_per_s": (reply_tokens - 1) / decoding if reply_tokens > 1 and decoding > 0 else None,
            "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
        }
        return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip(), stats


class _FirstTokenTimer:
    """A generate() streamer that notes when the first new token comes; the first put() is the prompt."""

    def __init__(self):
        self.puts = 0
        self.time = None

    def put(self, value):
        self.puts += 1
        if self.puts == 2:
            self.time = time.perf_counter()

    def end(self):
        pass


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
