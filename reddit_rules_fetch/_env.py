from __future__ import annotations


def load_dotenv_if_available() -> None:
    """Load ``.env`` from cwd when python-dotenv is installed (never required)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()
