"""LLM providers and the order they are tried in."""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BACKUP_MODEL = os.getenv("GROQ_BACKUP_MODEL", "openai/gpt-oss-20b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

PROVIDERS = ["groq", "groq-backup", "ollama"]
TEMPERATURE = 0
TIMEOUT = 30

UNAVAILABLE = ("The assistant cannot reach its language model right now. "
               "Please try again in a minute.")
RATE_LIMITED = ("The assistant has received too many questions in the last minute. "
                "Please wait a minute and ask again.")


def is_rate_limit(error):
    """True if a provider refused the request because of its rate limit (HTTP 429)."""
    return type(error).__name__ == "RateLimitError" or "429" in str(error)


def get_llm(provider):
    """Return the chat model for "groq", "groq-backup" or "ollama"."""
    if provider in ("groq", "groq-backup"):
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set. Add it to the .env file.")
        from langchain_groq import ChatGroq
        model = GROQ_MODEL if provider == "groq" else GROQ_BACKUP_MODEL
        return ChatGroq(model=model, temperature=TEMPERATURE, timeout=TIMEOUT,
                        max_retries=1)

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=OLLAMA_MODEL, temperature=TEMPERATURE)

    raise ValueError(f"Unknown provider '{provider}'. Use one of: {PROVIDERS}.")


def ask(prompt):
    """Send one message and return (reply, provider)."""
    for provider in PROVIDERS:
        try:
            reply = get_llm(provider).invoke(prompt)
            return reply.content.strip(), provider
        except Exception as error:
            print(f"[llm] {provider} failed: {type(error).__name__}: {error}", file=sys.stderr)
    return UNAVAILABLE, None


def main():
    prompt = " ".join(sys.argv[1:]) or "Say hello in five words."
    reply, provider = ask(prompt)
    print(f"provider: {provider}")
    print(reply)


if __name__ == "__main__":
    main()
