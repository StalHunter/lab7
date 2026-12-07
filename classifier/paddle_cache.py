"""Shared configuration for Paddle OCR caches."""

import os


def configure_paddle_cache() -> None:
    if os.name != "nt":
        return

    user_home = os.path.expanduser("~")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_cache = os.path.join(project_root, "venv", "PaddleXCache")
    os.makedirs(local_cache, exist_ok=True)

    cache_home = os.environ.get("PADDLE_PDX_CACHE_HOME")
    if cache_home is None:
        public_dir = os.environ.get("PUBLIC", r"C:\Users\Public")
        if not user_home.isascii() or not os.access(user_home, os.W_OK):
            if not public_dir.isascii():
                cache_home = local_cache
            else:
                cache_home = os.path.join(public_dir, "PaddleXCache")
        else:
            cache_home = local_cache
        os.environ["PADDLE_PDX_CACHE_HOME"] = cache_home

    try:
        os.makedirs(os.path.join(user_home, ".cache", "paddle", "dataset"), exist_ok=True)
    except PermissionError:
        cache_profile = os.path.join(local_cache, "profile")
        os.makedirs(
            os.path.join(cache_profile, ".cache", "paddle", "dataset"),
            exist_ok=True,
        )
        os.environ["USERPROFILE"] = cache_profile

