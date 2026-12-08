import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def env(name, default):
    return os.getenv(name, default)


def flag(name, default):
    return env(name, default).lower() in {"1", "true", "yes"}


def optional_float(name):
    value = os.getenv(name)
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    chat_model: str = field(default_factory=lambda: env("QA_CHAT_MODEL", "gpt-6.2-astra"))
    judge_model: str = field(default_factory=lambda: env("QA_JUDGE_MODEL", "gpt-6.2-astra"))
    embed_model: str = field(default_factory=lambda: env("QA_EMBED_MODEL", "text-embedding-3-large"))
    temperature: float | None = field(default_factory=lambda: optional_float("QA_TEMPERATURE"))
    chunk_size: int = field(default_factory=lambda: int(env("QA_CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(env("QA_CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(env("QA_TOP_K", "4")))
    hybrid: bool = field(default_factory=lambda: flag("QA_HYBRID", "true"))
    auto_ingest: bool = field(default_factory=lambda: flag("QA_AUTO_INGEST", "true"))
    docs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / env("QA_DOCS_DIR", "data/docs"))
    index_dir: Path = field(default_factory=lambda: PROJECT_ROOT / env("QA_INDEX_DIR", "index"))
    eval_set: Path = field(default_factory=lambda: PROJECT_ROOT / env("QA_EVAL_SET", "data/eval_set.jsonl"))
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / env("QA_REPORTS_DIR", "reports"))


def get_settings():
    return Settings()
