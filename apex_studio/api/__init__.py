"""Register the Studio's domain endpoints."""

from __future__ import annotations

from ..server import Router
from . import maps, optimizer, params, repo, runs, sim, suites, system


def register_all(router: Router) -> None:
    system.register(router)
    repo.register(router)
    maps.register(router)
    runs.register(router)
    sim.register(router)
    optimizer.register(router)
    params.register(router)
    suites.register(router)
