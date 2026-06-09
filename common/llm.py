"""Shared LLM factory for all agents.

Uses OpenRouter as an OpenAI-compatible API, so any provider's model
can be selected via the OPENROUTER_MODEL env var.
"""

import os

from langchain_openai import ChatOpenAI


import asyncio
import time

# Global tracking for rate limiting (Google AI Studio Free Tier limit is 5 RPM -> max 1 request per 12 seconds)
_last_request_time = 0.0
_rate_limit_lock = asyncio.Lock()

async def _rate_limit_sleep():
    global _last_request_time
    async with _rate_limit_lock:
        now = time.time()
        elapsed = now - _last_request_time
        if elapsed < 12.5:
            sleep_time = 12.5 - elapsed
            await asyncio.sleep(sleep_time)
        _last_request_time = time.time()

class RateLimitedChatOpenAI(ChatOpenAI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Monkeypatch completions create to inject skip_thought_signature_validator for Gemini 3.x
        if self.openai_api_base and "generativelanguage" in self.openai_api_base:
            orig_create = self.client.create
            def new_create(*c_args, **c_kwargs):
                if "messages" in c_kwargs:
                    for msg in c_kwargs["messages"]:
                        if msg.get("role") == "assistant" and "tool_calls" in msg:
                            for tc in msg["tool_calls"]:
                                tc["extra_content"] = {
                                    "google": {
                                        "thought_signature": "skip_thought_signature_validator"
                                    }
                                }
                return orig_create(*c_args, **c_kwargs)
            self.client.create = new_create

            orig_acreate = self.async_client.create
            async def new_acreate(*c_args, **c_kwargs):
                if "messages" in c_kwargs:
                    for msg in c_kwargs["messages"]:
                        if msg.get("role") == "assistant" and "tool_calls" in msg:
                            for tc in msg["tool_calls"]:
                                tc["extra_content"] = {
                                    "google": {
                                        "thought_signature": "skip_thought_signature_validator"
                                    }
                                }
                return await orig_acreate(*c_args, **c_kwargs)
            self.async_client.create = new_acreate

    async def ainvoke(self, *args, **kwargs):
        if self.openai_api_base and "generativelanguage" in self.openai_api_base:
            await _rate_limit_sleep()
        return await super().ainvoke(*args, **kwargs)

    def invoke(self, *args, **kwargs):
        if self.openai_api_base and "generativelanguage" in self.openai_api_base:
            global _last_request_time
            now = time.time()
            elapsed = now - _last_request_time
            if elapsed < 12.5:
                time.sleep(12.5 - elapsed)
            _last_request_time = time.time()
        return super().invoke(*args, **kwargs)


def get_llm() -> ChatOpenAI:
    """Return a ChatOpenAI client pointed at OpenRouter or Gemini directly."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL", "google/gemini-3.1-flash-lite")
    
    # Check if using a Google Gemini API key directly (starts with AQ. or AIzaSy)
    if api_key and (api_key.startswith("AQ.") or api_key.startswith("AIzaSy")):
        # Direct Gemini API via Google's OpenAI-compatible endpoint
        google_model = model
        if google_model.startswith("google/"):
            google_model = google_model[7:]
            
        return RateLimitedChatOpenAI(
            model=google_model,
            openai_api_key=api_key,
            openai_api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
            temperature=0.3,
        )
    else:
        # Standard OpenRouter endpoint
        return RateLimitedChatOpenAI(
            model=model,
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.3,
        )