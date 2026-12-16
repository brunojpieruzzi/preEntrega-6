"""Construcción del modelo de lenguaje según el proveedor configurado en .env."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv(Path(__file__).resolve().parent / ".env")


def get_llm() -> BaseChatModel:
    proveedor = os.getenv("LLM_PROVIDER", "anthropic").lower()
    modelo = os.getenv("LLM_MODEL")

    if proveedor == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("Falta ANTHROPIC_API_KEY. Copiá .env.example como .env y completala.")
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=modelo or "claude-sonnet-5-5", max_tokens=4096)

    if proveedor == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("Falta OPENAI_API_KEY. Copiá .env.example como .env y completala.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=modelo or "gpt-4o-mini", temperature=0)

    raise ValueError(f"LLM_PROVIDER inválido: {proveedor!r} (usá 'anthropic' u 'openai')")
