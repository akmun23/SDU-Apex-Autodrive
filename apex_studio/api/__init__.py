"""Register the Studio's domain endpoints."""

from __future__ import annotations

from ..server import Router
from . import repo, system


def register_all(router: Router) -> None:
    system.register(router)
    repo.register(router)
