"""Entry point for Vercel. Locally, use `outage serve`."""

import sys
from pathlib import Path

# Vercel installs the dependencies but not this package
sys.path.insert(0, str(Path(__file__).parent / "src"))

from outage_detective.api import create_app

app = create_app()
