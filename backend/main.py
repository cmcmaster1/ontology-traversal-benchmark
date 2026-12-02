"""Backend entry point.

Run the clinical backend with:
    uv run python -m backend.main
or:
    uv run uvicorn backend.main:app --reload
"""

from __future__ import annotations

from backend.app import create_app
from backend.config import get_settings

app = create_app()


def main() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        log_level=settings.log_level,
    )


if __name__ == "__main__":
    main()
