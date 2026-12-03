"""
Unwrapping of one tile with quality data and temporal re-anchoring (K11).
"""

import numpy as np
import pytest

from offaxisholo.realtime import TemporalUnwrapper, residue_count, unwrap_tile

N = 64


def wrap(phase):
    return np.angle(np.exp(1j * phase))


def bump(height=20.0):
    y, x = np.indices((N, N), dtype=float)
    return height * np.exp(-((x - N / 2) ** 2 + (y - N / 2) ** 2) / (2 * 10.0**2))


def centred(phase):
    return phase - np.nanmean(phase)


@pytest.mark.parametrize("method", ["fast2d", "least_squares"])
def test_smooth_tile_is_recovered_and_consistent(method):
    truth = bump()
    tile = unwrap_tile(wrap(truth), method)
    np.testing.assert_allclose(centred(tile.phase_rad), centred(truth), atol=1e-8)
    assert tile.method == method and tile.n_residues == 0 and tile.n_valid == N * N
    assert tile.consistent and tile.max_congruence_error_rad < 1e-6
    assert tile.quality()["unwrap_method"] == method


def test_none_keeps_the_wrapped_phase():
    wrapped = wrap(bump())
    tile = unwrap_tile(wrapped, "none")
    assert tile.phase_rad is wrapped and tile.consistent


def test_least_squares_is_consistent_only_when_congruent():
    rng = np.random.default_rng(1)
    wrapped = wrap(bump() + 0.8 * rng.standard_normal((N, N)))
    plain = unwrap_tile(wrapped, "least_squares")
    congruent = unwrap_tile(wrapped, "least_squares", congruent=True)
    assert plain.n_residues > 0 and plain.n_residues == congruent.n_residues
    assert not plain.consistent and plain.max_congruence_error_rad > 0.1
    assert congruent.consistent and congruent.congruent
    assert unwrap_tile(wrapped, "fast2d").consistent  # fast2d adds multiples of 2 pi


def test_residues_of_a_vortex():
    y, x = np.indices((N, N), dtype=float)
    vortex = np.arctan2(y - N / 2 + 0.5, x - N / 2 + 0.5)  # one charge-1 singularity
    assert residue_count(vortex) == 1
    valid = np.ones((N, N), bool)
    valid[N // 2 - 2 : N // 2 + 2, N // 2 - 2 : N // 2 + 2] = False
    assert residue_count(vortex, valid) == 0


def test_valid_mask_leaves_nan_outside():
    truth = bump()
    valid = np.ones((N, N), bool)
    valid[:, :8] = False
    for method in ("fast2d", "least_squares"):
        tile = unwrap_tile(wrap(truth), method, valid=valid)
        assert np.isnan(tile.phase_rad[:, :8]).all() and tile.n_valid == valid.sum()
        np.testing.assert_allclose(
            centred(tile.phase_rad[:, 8:]), centred(truth[:, 8:]), atol=1e-6
        )


def test_invalid_arguments():
    wrapped = wrap(bump())
    with pytest.raises(ValueError, match="Unknown"):
        unwrap_tile(wrapped, "kamui")
    with pytest.raises(ValueError, match="congruent"):
        unwrap_tile(wrapped, "fast2d", congruent=True)
    with pytest.raises(ValueError, match="shape"):
        unwrap_tile(wrapped, valid=np.ones((3, 3), bool))
    with pytest.raises(ValueError, match="reanchor_every"):
        TemporalUnwrapper(reanchor_every=0)


def growing_fields(steps, per_step, jump_at=None):
    """Fields of a bump growing by ``per_step`` rad per layer.

    From layer ``jump_at`` on, the bump is 4 rad higher (missing captures: the
    increment exceeds pi in the centre, so temporal unwrapping loses 2 pi there,
    while the smooth bump stays spatially unwrappable).
    """
    shape = bump(1.0)
    for k in range(steps):
        phase = shape * per_step * k
        if jump_at is not None and k >= jump_at:
            phase = phase + 4.0 * shape
        yield phase, np.exp(1j * phase)


def test_temporal_without_options_is_unchanged():
    tracker = TemporalUnwrapper()
    for _, field in growing_fields(10, 0.5):
        tracker.update(field)
    assert tracker.n_updates == 10 and tracker.reanchored == []
    assert tracker.mismatch_fraction is None


def test_reanchoring_every_n_layers_recovers_after_a_bad_layer():
    plain, anchored = TemporalUnwrapper(), TemporalUnwrapper(reanchor_every=5)
    for k, (truth, field) in enumerate(growing_fields(20, 0.6, jump_at=7)):
        plain.update(field)
        anchored.update(field)
        if k == 8:  # after the jump the plain tracker has lost 2 pi
            assert np.abs(centred(plain.phase) - centred(truth)).max() > 3.0
    assert anchored.reanchored == [5, 10, 15, 20]
    np.testing.assert_allclose(centred(anchored.phase), centred(truth), atol=1e-8)
    assert np.abs(centred(plain.phase) - centred(truth)).max() > 3.0


def test_mismatch_check_reanchors_at_once():
    tracker = TemporalUnwrapper(max_mismatch_fraction=0.01)
    truth = None
    for truth, field in growing_fields(12, 0.6, jump_at=7):  # noqa: B007
        tracker.update(field)
    assert tracker.reanchored and tracker.reanchored[0] in (8, 9)
    np.testing.assert_allclose(centred(tracker.phase), centred(truth), atol=1e-8)
