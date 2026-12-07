"""Live connection to the DHM service (L5; extra ``[live]``: ``dhmconnect`` client +
pyzmq).

The GUI connects as **observer** (O9): it reads the status and subscribes to the live
socket, but never configures the service or starts / stops the live mode. When no
service is reachable the GUI can start the *simulated* service of ``dhmconnect.testing``
instead (decision G1: version 0 is developed against it); that private test service is
configured and put into live mode by the GUI itself, and the GUI shows a warning that
the data are simulated. No Qt here.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .sources import LiveSource

__all__ = ["LiveConnection", "status_summary", "connect", "start_simulated"]


def status_summary(status: dict) -> dict:
    """The fields of a service ``status`` reply the status bar shows."""
    background = status.get("background") or {}
    age = background.get("age_s") if isinstance(background, dict) else None
    return {
        "state": status.get("state", "?"),
        "queue": status.get("queue_depth"),
        "dropped_frames": status.get("dropped_frames"),
        "background_age_s": age,
        "parameter_set_id": status.get("parameter_set_id"),
        "warnings": list(status.get("warnings") or []),
    }


@dataclass
class LiveConnection:
    """A connected client, its live source and (in simulation) the private service."""

    client: Any
    source: LiveSource
    simulated: bool = False
    service: Any = None
    connected_utc: float = field(default_factory=time.time)

    def status(self) -> dict:
        """Current :func:`status_summary` (one request to the service)."""
        return status_summary(self.client.status())

    def close(self) -> None:
        """Close the subscription, the client and a simulated service."""
        try:
            self.source.close()
        finally:
            try:
                self.client.close()
            finally:
                if self.service is not None:
                    self.service.stop()


def connect(
    host: str,
    port: int = 27183,
    *,
    buffer: str = "hologram",
    timeout_s: float = 3.0,
    client_id: str | None = None,
) -> LiveConnection:
    """Connect to a running service as observer and subscribe to its live socket.

    Raises
    ------
    ImportError
        Without ``dhmconnect`` / ``pyzmq`` (install the extra ``[live]``).
    dhmconnect.client.DhmUnavailable
        When no service answers.
    """
    from dhmconnect.client import ClientConfig, DhmServiceClient

    config = ClientConfig(
        host=host,
        client_id=client_id or f"offaxisholo-gui-{uuid.uuid4().hex[:8]}",
        command_port=int(port),
        role="observer",
        client_name="offaxisholo-gui",
        timeout_s=timeout_s,
    )
    client = DhmServiceClient(config)
    client.connect()
    return LiveConnection(client, LiveSource(client, buffer=buffer))


def start_simulated(
    *,
    shape: tuple[int, int] = (256, 256),
    max_rate_hz: float = 10.0,
    buffer: str = "hologram",
) -> LiveConnection:
    """Start the simulated service of ``dhmconnect.testing`` in this process and go
    live.

    Only for development and demonstrations: the data are simulated.
    """
    from dhmconnect.testing import InProcessService

    service = InProcessService(shape=shape)
    controller = service.client(client_id="offaxisholo-gui-simulation")
    controller.connect()
    controller.configure("simulation", service.parameter_set())
    controller.acquire_background(4).wait(30.0)
    connection = LiveConnection(
        controller,
        LiveSource(controller, buffer=buffer),
        simulated=True,
        service=service,
    )
    controller.live_start(
        max_rate_hz=max_rate_hz, binning=1, outputs=["hologram", "phase", "intensity"]
    )
    return connection
