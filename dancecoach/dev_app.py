"""Run a local DanceCoach development server with the checked-out web sources."""
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

site = Path(__file__).resolve().parent / 'site'
state = Path(os.environ.setdefault('DANCECOACH_STATE', str(Path.home() / '.local/state/dancecoach-dev')))
state.mkdir(mode=0o700, parents=True, exist_ok=True)

from . import reference_api, takes_api

reference_api.fixture = site / '1/reference.json'
app = FastAPI()
app.include_router(reference_api.router)
app.include_router(takes_api.router)
app.mount('/dancecoach', StaticFiles(directory=site, html=True), name='dancecoach')
