"""Runtime configuration. Every secret/credential comes from the environment (.env), never from code."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:  # python-dotenv loads .env into os.environ; real environment variables win over .env
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # stdlib fallback when python-dotenv is not installed
    _env_file = PROJECT_ROOT / ".env"
    if _env_file.is_file():
        for _line in _env_file.read_text(encoding="utf-8").splitlines():
            _s = _line.strip()
            if _s and not _s.startswith("#") and "=" in _s:
                _k, _v = _s.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

MIN_SECRET_LENGTH = 32
ALLOWED_ALGORITHMS = {"HS256", "HS384", "HS512"}


def _get(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def database_path() -> Path:
    raw = Path(_get("DATABASE_PATH", "data/aicic_operations.db"))
    return raw if raw.is_absolute() else PROJECT_ROOT / raw


def jwt_secret() -> str:
    secret = _get("JWT_SECRET_KEY")
    if len(secret) < MIN_SECRET_LENGTH or secret.startswith("replace-with"):
        raise RuntimeError(
            "JWT_SECRET_KEY is missing, too short (<32 chars) or still the placeholder. Generate one with: "
            'python -c "import secrets; print(secrets.token_urlsafe(48))" and put it in .env'
        )
    return secret


def jwt_algorithm() -> str:
    alg = _get("JWT_ALGORITHM", "HS256")
    if alg not in ALLOWED_ALGORITHMS:
        raise RuntimeError(f"JWT_ALGORITHM must be one of {sorted(ALLOWED_ALGORITHMS)}")
    return alg


def token_expire_minutes() -> int:
    return int(_get("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))


def hash_iterations() -> int:
    return int(_get("PASSWORD_HASH_ITERATIONS", "260000"))


def risk_thresholds() -> tuple[float, float]:
    """Probability cut-offs for the Low / Medium / High risk bands (a stated policy, tune from Phase 4 terciles)."""
    low = float(_get("RISK_LOW_THRESHOLD", "0.40"))
    high = float(_get("RISK_HIGH_THRESHOLD", "0.55"))
    if not 0.0 <= low < high <= 1.0:
        raise RuntimeError("Need 0 <= RISK_LOW_THRESHOLD < RISK_HIGH_THRESHOLD <= 1")
    return low, high


def seed_user_specs() -> list[tuple[str, str, str]]:
    """(username, password, role) for the accounts created at start-up from .env."""
    specs = []
    for prefix, role in (("ADMIN", "admin"), ("STAFF", "staff")):
        user, pwd = _get(f"{prefix}_USERNAME"), _get(f"{prefix}_PASSWORD")
        if user and pwd:
            if len(pwd) < 8:
                raise RuntimeError(f"{prefix}_PASSWORD must be at least 8 characters")
            specs.append((user, pwd, role))
    return specs


def api_base_url() -> str:
    return _get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
