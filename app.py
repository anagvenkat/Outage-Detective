"""Entry point for Vercel. Locally, use `outage serve`."""

from outage_detective.api import create_app

app = create_app()
