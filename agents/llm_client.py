"""
Shared Mistral LLM client.
Provides a simple call_llm() helper used by all agents.
"""

import os
from mistralai.client import Mistral

_client: Mistral | None = None


def get_client() -> Mistral:
    global _client
    if _client is None:
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY environment variable not set")
        _client = Mistral(api_key=api_key)
    return _client


def call_llm(system_prompt: str, user_message: str, model: str = "mistral-small-latest") -> str:
    """
    Call the Mistral API and return the assistant's reply as a string.
    """
    client = get_client()
    response = client.chat.complete(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content.strip()
