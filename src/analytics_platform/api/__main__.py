import uvicorn

from analytics_platform.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "analytics_platform.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
