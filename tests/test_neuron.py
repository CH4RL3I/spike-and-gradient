import numpy as np
import pytest

from mlfs import neuron
from mlfs.neuron import (
    HHParams,
    LIFParams,
    count_spikes,
    hh_firing_rate,
    hh_rheobase,
    lif_rate_analytic,
    rates,
    simulate_hh,
    simulate_lif,
    steady_state,
)


def test_rate_functions_finite_at_singularities():
    for v in (-55.0, -40.0):
        assert all(np.isfinite(r) for r in rates(np.array(v)))
    a, b = rates(np.array(-40.0))[0], rates(np.array(-40.0 + 1e-4))[0]
    assert a == pytest.approx(b, rel=1e-4)


def test_resting_potential_near_minus_65():
    t, s = simulate_hh(0.0, T=100.0, dt=0.05)
    assert s[-1, 0] == pytest.approx(-65.0, abs=1.0)
    assert count_spikes(s[:, 0], t) == 0
    m, h, n = steady_state(-65.0)
    assert (m, h, n) == pytest.approx((0.053, 0.596, 0.318), abs=1e-3)


def test_no_spike_for_small_current():
    t, s = simulate_hh(np.array([1.0, 2.0]), T=200.0, dt=0.05)
    assert count_spikes(s[:, 0], t).tolist() == [0, 0]
    assert s[:, 0].max() < -40.0


def test_action_potential_shape():
    t, s = simulate_hh(10.0, T=30.0, dt=0.01)
    V = s[:, 0]
    assert 20.0 < V.max() < 50.0  # overshoot toward ENa = 50 mV
    assert V.min() < -70.0  # afterhyperpolarisation toward EK = -77 mV
    assert np.all((s[:, 1:] >= 0) & (s[:, 1:] <= 1))  # gating variables are probabilities


def test_hh_samples_time_dependent_current_at_the_start_of_each_step():
    params = HHParams(C=2.0, gNa=0.0, gK=0.0, gL=0.0)

    times, states = simulate_hh(I=0.0, T=1.0, dt=0.25, p=params, current_fn=lambda t: 4.0 * t)

    np.testing.assert_array_equal(times, [0.0, 0.25, 0.5, 0.75, 1.0])
    # Without ionic currents, each step adds dt * current / capacitance.
    np.testing.assert_allclose(
        states[:, 0] - states[0, 0], [0.0, 0.0, 0.125, 0.375, 0.75], atol=1e-12
    )


def test_count_spikes_excludes_the_cutoff_and_counts_threshold_contacts_once():
    voltage = np.column_stack(([0, 1, 2, 0, 1, 0, 2], [0, 0, 1, 2, 1, 2, 0]))

    counts = count_spikes(voltage, np.arange(7), threshold=1.0, t_min=1.0)

    np.testing.assert_array_equal(counts, [2, 1])


def test_repetitive_spiking_above_rheobase_and_rheobase_range():
    rheo = hh_rheobase()
    assert 5.0 < rheo < 8.0  # literature: about 6-7 uA/cm2 for the standard parameters
    assert hh_firing_rate(np.array([rheo - 1.0]), T=300, dt=0.025)[0] == 0
    rates_hz = hh_firing_rate(np.array([rheo + 1.0, 15.0]), T=300, dt=0.025)
    assert np.all(rates_hz > 40)  # HH onset is abrupt, at roughly 50-60 Hz


def test_hh_firing_rate_uses_only_the_post_settling_duration(monkeypatch):
    currents = np.array([4.0, 8.0])

    def trace(I, T, dt):
        np.testing.assert_array_equal(I, currents)
        assert (T, dt) == (8.0, 2.0)
        states = np.zeros((5, 4, 2))
        states[:, 0] = [[-1, -1], [1, -1], [-1, 1], [1, -1], [1, 1]]
        return np.arange(0.0, 9.0, 2.0), states

    monkeypatch.setattr(neuron, "simulate_hh", trace)

    np.testing.assert_allclose(
        hh_firing_rate(currents, T=8.0, dt=2.0, t_settle=2.0), [1000 / 6, 2000 / 6]
    )


def test_hh_rheobase_refines_onset_below_the_first_coarse_spike(monkeypatch):
    passes = []

    def firing_rate(currents, **options):
        assert options == {"T": 75.0, "dt": 0.025, "t_settle": 20.0}
        passes.append(currents)
        return np.where(currents >= 4.93, 30.0, 0.0)

    monkeypatch.setattr(neuron, "hh_firing_rate", firing_rate)

    assert hh_rheobase(lo=4.0, hi=5.0, T=75.0, t_settle=20.0) == pytest.approx(4.95)
    coarse, fine = passes
    np.testing.assert_allclose(coarse, [4.0, 4.5, 5.0])
    np.testing.assert_allclose(fine[[0, -1]], [4.5, 5.0])
    np.testing.assert_allclose(np.diff(fine), 0.05)


def test_rk4_is_fourth_order():
    def v_end(dt):
        _, s = simulate_hh(10.0, T=8.0, dt=dt)
        return s[-1]

    dts = [0.05, 0.025, 0.0125, 0.00625]
    ends = [v_end(dt) for dt in dts]
    errs = [np.abs(ends[i] - ends[i + 1]).max() for i in range(3)]  # step-halving differences
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert all(3.6 < o < 4.6 for o in orders), orders


@pytest.mark.parametrize("I", [1.6, 2.0, 3.0])
def test_lif_rate_matches_analytic(I):
    p = LIFParams()
    _, _, spikes = simulate_lif(I, T=2000.0, dt=0.01, p=p)
    rate = len(spikes) / 2.0
    assert rate == pytest.approx(float(lif_rate_analytic(I, p)), rel=0.02)


def test_lif_silent_below_threshold():
    p = LIFParams()
    I = 0.99 * (p.V_th - p.V_rest) / p.R
    assert lif_rate_analytic(I, p) == 0
    assert len(simulate_lif(I, T=500.0, p=p)[2]) == 0


def test_lif_analytic_rate_handles_threshold_and_custom_reset():
    params = LIFParams(tau=7.0, R=2.0, V_rest=-2.0, V_th=1.0, V_reset=-1.0, t_ref=3.0)

    with np.errstate(divide="raise", invalid="raise"):
        rates_hz = lif_rate_analytic([0.0, 1.5, 2.5], params)

    np.testing.assert_allclose(rates_hz, [0.0, 0.0, 1000 / (3 + 7 * np.log(2))])


def test_lif_trace_records_reset_and_full_refractory_period():
    # With one half-life per step, the voltage moves halfway toward 1.5 mV.
    params = LIFParams(tau=0.5 / np.log(2), R=1.0, V_rest=0.0, V_th=1.0, V_reset=0.25, t_ref=1.0)

    times, voltage, spikes = simulate_lif(1.5, T=3.0, dt=0.5, p=params)

    np.testing.assert_array_equal(times, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    np.testing.assert_allclose(voltage, [0.0, 0.75, 0.25, 0.25, 0.25, 0.875, 0.25])
    np.testing.assert_array_equal(spikes, [1.0, 3.0])
