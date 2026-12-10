"""Remote computation for embedded use (L14) against dhmconnect.testing with
previews."""

import numpy as np
import pytest

pytest.importorskip("zmq")
pytest.importorskip("dhmconnect.testing")

from offaxisholo.gui.compute import (  # noqa: E402
    LocalCompute,
    RemoteCompute,
    RemoteOnlyError,
    make_compute,
)
from offaxisholo.gui.controller import ReconstructionController  # noqa: E402
from offaxisholo.gui.sources import ArraySource  # noqa: E402


@pytest.fixture
def service():
    from dhmconnect.testing import InProcessService

    with InProcessService(shape=(64, 64), previews=True) as svc:
        with svc.client() as client:
            client.configure("sim", svc.parameter_set())
            client.acquire_background(4).wait(30.0)
            frames = np.stack([f.image for f in svc.gateway.grab(3)])
            yield svc, client, frames


@pytest.fixture
def remote_config(service):
    from offaxisholo.config.parameter_set import to_realtime_config

    svc, _, _ = service
    parameter_set = svc.parameter_set()
    parameter_set["reconstruction"]["mask"]["size_px"] = 8
    parameter_set["reconstruction"]["crop_px"] = 64
    parameter_set["camera"]["roi_shape_px"] = [64, 64]
    return to_realtime_config(parameter_set, size=64, order=(-16, -16))


def test_make_compute_modes(service):
    _, client, _ = service
    assert isinstance(make_compute("local"), LocalCompute)
    assert isinstance(make_compute("remote", client.previews), RemoteCompute)
    with pytest.raises(ValueError):
        make_compute("remote_only")
    with pytest.raises(ValueError):
        make_compute("cloud", client.previews)


def test_remote_only_refuses_every_local_computation(service):
    _, client, frames = service
    compute = make_compute("remote_only", client.previews)
    with pytest.raises(RemoteOnlyError, match="remote_only"):
        compute.calibrate_order(list(frames), 10.0)
    with pytest.raises(RemoteOnlyError):
        compute.reconstruct(list(frames), [], None)
    with pytest.raises(RemoteOnlyError):
        compute.radial_psd(np.zeros((4, 4)), (1.0, 1.0))
    allowed = make_compute("remote", client.previews)
    assert allowed.radial_psd(
        np.random.default_rng(0).normal(size=(32, 32)), (0.1, 0.1)
    )


def test_views_compute_on_the_service(qtbot, service, remote_config):
    _, client, frames = service
    controller = ReconstructionController(
        make_compute("remote_only", client.previews), delay_ms=1
    )
    try:
        with qtbot.waitSignal(controller.display_ready, timeout=15000) as blocker:
            controller.set_config(remote_config)
            controller.set_source(ArraySource(frames))  # no local background needed
        display = blocker.args[0]
        assert display.meta["remote"] is True and display.spectrum.data.shape == (
            64,
            64,
        )
        assert display.phase.pixel == pytest.approx((0.0869, 0.0869))
        assert display.phase.title == "Phase (unwrapped)"  # unwrapped on the service
        with qtbot.waitSignal(controller.display_ready, timeout=15000):
            controller.set_z(3e-6)
        assert controller.repropagations == 1
        assert controller.last_preview.z == pytest.approx(3e-6)
    finally:
        controller.shutdown()


def test_remote_stability_map(service):
    _, client, frames = service
    result = make_compute("remote_only", client.previews).averaged_with_stability(
        list(frames), [], None
    )
    assert result.stability.shape[0] > 0 and np.nanmax(result.stability) <= 1.0001


def test_sources_declare_their_compute_capability(service):
    from offaxisholo.gui.sources import LiveSource

    assert ArraySource(np.zeros((4, 4))).compute == "local"
    assert LiveSource.compute == "remote"
