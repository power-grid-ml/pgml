"""Adoption-path hosting capacity and the probabilistic PV hosting capacity.

Tolerances: like :mod:`tests.studies.test_hosting`, every reported power is the largest
verified one within the bisection tolerance (``tol_w`` given per test, or 0.1 % of the
upper bracket); comparisons against :func:`hosting_capacity` therefore allow twice the
tolerance of the two searches.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pgml.errors import InputError
from pgml.schemas.grid_schema import Generator, Load
from pgml.studies import (
    AdoptionHostingCapacity,
    HostingCapacity,
    HostingLimits,
    PVHostingCapacity,
    PVHostingConfig,
    adoption_hosting_capacity,
    draw_pv_paths,
    enhancement_sensitivities,
    hosting_capacity,
    minimum_load_operating_point,
    pv_connections,
    pv_hosting_capacity,
)

from .grids import lv_feeder_with_switch, stressed_feeder, two_bus

RISE = HostingLimits(v_min_pu=None, v_max_pu=None, v_rise_max_pu=0.03)


def test_rise_limit_equals_the_band_limit_from_an_unloaded_base():
    # two_bus without load: the base voltage at bus 2 is the source voltage, so a rise of
    # 3 % over the base is the band 1.03 pu.
    band = hosting_capacity(
        two_bus(), candidates=[2], limits=HostingLimits(v_max_pu=1.03), tol_w=1.0
    )
    rise = adoption_hosting_capacity(two_bus(), [[(2, 1.0e3)]], limits=RISE, tol_w=1.0)
    assert rise.binding[0] == {"kind": "voltage_rise", "node_id": 2, "phase": "a"}
    assert abs(rise.p_max_w[0] - band.p_max_w[0]) <= 2.0
    assert rise.margins["v_rise_pu"][0] >= 0.0
    assert rise.margins["v_rise_pu"][0] < 1.0e-4


def test_rise_is_measured_from_the_loaded_base_case():
    # A load at bus 2 lowers the base voltage; the rise limit follows the base, the
    # absolute band does not: the rise limit admits more generation than the band
    # 1.03 pu would from the lowered base only if the base sits below 1 pu.
    grid = two_bus()
    grid = grid.model_copy(
        update={
            "appliances": [
                *grid.appliances,
                Load(id=5, node=2, phases=grid.nodes[1].phases, p_nom_w=5.0e3),
            ]
        }
    )
    rise = adoption_hosting_capacity(
        grid, [[(2, 1.0e3)]], limits=RISE, base_operating_point="nameplate", tol_w=1.0
    )
    band = adoption_hosting_capacity(
        grid,
        [[(2, 1.0e3)]],
        limits=HostingLimits(v_min_pu=None, v_max_pu=1.03),
        base_operating_point="nameplate",
        tol_w=1.0,
    )
    assert rise.binding[0]["kind"] == "voltage_rise"
    assert band.binding[0]["kind"] == "voltage"
    assert rise.p_max_w[0] < band.p_max_w[0]


@pytest.mark.parametrize("first", [3, 4])
def test_a_dominant_first_unit_is_the_single_bus_hosting_capacity(first):
    grid = stressed_feeder()
    other = 7 - first
    single = hosting_capacity(grid, candidates=[first], limits=RISE, tol_w=10.0)
    path = adoption_hosting_capacity(
        grid, [[(first, 1.0e9), (other, 1.0e3)]], limits=RISE, tol_w=10.0
    )
    assert path.binding[0]["kind"] == single.binding[0]["kind"]
    assert abs(path.p_max_w[0] - single.p_max_w[0]) <= 20.0
    assert path.units_installed[0] < 1.0


def test_beyond_the_path_total_every_unit_scales():
    grid = stressed_feeder()
    small = adoption_hosting_capacity(
        grid, [[(3, 500.0), (4, 500.0)]], limits=RISE, tol_w=10.0
    )
    split = adoption_hosting_capacity(
        grid, [[(3, 5.0e8), (4, 5.0e8)]], limits=RISE, tol_w=10.0
    )
    # the bisection of the second path ends inside its first unit (bus 3 alone)
    assert split.units_installed[0] < 1.0
    # beyond the 1 kW total, the first path carries equal shares at both buses
    assert small.units_installed[0] == pytest.approx(small.p_max_w[0] / 500.0)
    both = adoption_hosting_capacity(
        grid, [[(3, 1.0), (4, 1.0)], [(4, 1.0), (3, 1.0)]], limits=RISE, tol_w=10.0
    )
    assert abs(both.p_max_w[0] - small.p_max_w[0]) <= 20.0
    assert abs(both.p_max_w[1] - small.p_max_w[0]) <= 20.0


def test_a_path_matches_a_serial_solve_at_its_reported_power():
    from pgml import simulate

    grid = stressed_feeder()
    res = adoption_hosting_capacity(
        grid, [[(4, 4.0e3), (3, 6.0e3), (4, 2.0e3)]], limits=RISE, tol_w=5.0
    )
    t = float(res.p_max_w[0])
    # installed per bus at t: the path order, the last unit partial or scaled
    sizes = np.array([4.0e3, 6.0e3, 2.0e3])
    if t > sizes.sum():
        unit = sizes * t / sizes.sum()
    else:
        unit = np.clip(t - (np.cumsum(sizes) - sizes), 0.0, sizes)
    per_bus = {4: unit[0] + unit[2], 3: unit[1]}
    ph = grid.nodes[2].phases

    def rise_at(scale: float) -> float:
        base = grid.model_copy(
            update={
                "appliances": [a for a in grid.appliances if not isinstance(a, Load)]
            }
        )
        added = base.model_copy(
            update={
                "appliances": [
                    *base.appliances,
                    *(
                        Generator(id=90 + b, node=b, phases=ph, p_nom_w=p * scale)
                        for b, p in per_bus.items()
                    ),
                ]
            }
        )
        v0 = np.abs(simulate(base).v.numpy()).ravel()
        v1 = np.abs(simulate(added).v.numpy()).ravel()
        u_ln = 400.0 / np.sqrt(3.0)
        return float(((v1 - v0) / u_ln)[3:].max())

    assert res.binding[0]["kind"] == "voltage_rise"
    assert rise_at(1.0) <= 0.03 + 1e-9
    assert rise_at(1.0 + 3.0 * 5.0 / t) > 0.03


def test_line_ampacity_override_binds_the_named_line():
    grid = lv_feeder_with_switch(i_max_a=250.0)
    limits = HostingLimits(v_min_pu=None, v_max_pu=None, v_rise_max_pu=0.5)
    free = adoption_hosting_capacity(grid, [[(4, 1.0e3)]], limits=limits)
    tight = adoption_hosting_capacity(
        grid, [[(4, 1.0e3)]], limits=limits, line_ampacity_a={22: 50.0}
    )
    assert tight.binding[0] == {"kind": "line", "branch_id": 22}
    assert tight.p_max_w[0] < free.p_max_w[0]
    with pytest.raises(InputError, match="no line"):
        adoption_hosting_capacity(grid, [[(4, 1.0e3)]], line_ampacity_a={20: 10.0})
    with pytest.raises(InputError, match="positive"):
        adoption_hosting_capacity(grid, [[(4, 1.0e3)]], line_ampacity_a={22: 0.0})


def test_path_inputs_are_checked():
    grid = stressed_feeder()
    with pytest.raises(InputError):
        adoption_hosting_capacity(grid, [])
    with pytest.raises(InputError):
        adoption_hosting_capacity(grid, [[]])
    with pytest.raises(InputError, match="unknown node"):
        adoption_hosting_capacity(grid, [[(99, 1.0)]])
    with pytest.raises(InputError, match="positive"):
        adoption_hosting_capacity(grid, [[(3, -1.0)]])


def test_adoption_result_round_trips_through_json():
    res = adoption_hosting_capacity(stressed_feeder(), [[(3, 2.0e3), (4, 3.0e3)]])
    back = AdoptionHostingCapacity.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.to_dict() == res.to_dict()


def test_minimum_load_operating_point_scales_loads_and_removes_generation():
    grid = stressed_feeder()
    grid = grid.model_copy(
        update={
            "appliances": [
                *grid.appliances,
                Generator(id=7, node=4, phases=grid.nodes[3].phases, p_nom_w=9.0e3),
                Load(id=8, node=3, phases=grid.nodes[2].phases, p_nom_w=-2.0e3),
            ]
        }
    )
    base = minimum_load_operating_point(grid, 0.1)
    assert base[2] == {"p_w": pytest.approx(4.5e3), "q_var": pytest.approx(1.2e3)}
    assert base[7] == {"p_w": 0.0, "q_var": 0.0}
    assert base[8]["p_w"] == 0.0
    assert pv_connections(grid) == [(2, 3), (3, 4)]


def test_pv_paths_are_reproducible_and_follow_the_size_rule():
    cfg = PVHostingConfig(n_placements=5, seed=3)
    conns = [(1, 3), (2, 4), (3, 4)]
    a, b = draw_pv_paths(conns, cfg), draw_pv_paths(conns, cfg)
    assert a == b
    assert len(a) == 5 and all(len(p) == 3 for p in a)
    sizes = np.array([w for p in a for _, w in p]) / 1e3
    assert sizes.min() >= cfg.unit_min_kwp and sizes.max() <= cfg.unit_max_kwp
    assert sorted(n for n, _ in a[0]) == [3, 4, 4]


def test_pv_hosting_capacity_reports_the_distribution_over_paths():
    cfg = PVHostingConfig(n_placements=6, seed=1, feed_in_per_kwp=0.8)
    res = pv_hosting_capacity(stressed_feeder(), cfg)
    assert res.hc_wp.shape == (6,)
    np.testing.assert_allclose(res.hc_wp, res.adoption.p_max_w / 0.8)
    assert res.low_wp <= res.median_wp
    assert sum(res.binding_shares().values()) == pytest.approx(1.0)
    assert res.adoption.base_case_feasible
    back = PVHostingCapacity.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.to_dict() == res.to_dict()
    again = pv_hosting_capacity(stressed_feeder(), cfg)
    np.testing.assert_array_equal(again.hc_wp, res.hc_wp)


def test_enhancement_refuses_the_rise_limit():
    with pytest.raises(InputError, match="v_rise_max_pu"):
        enhancement_sensitivities(stressed_feeder(), limits=RISE)


def test_older_hosting_dicts_without_the_rise_margin_still_load():
    res = hosting_capacity(two_bus(), candidates=[2], limits=HostingLimits())
    data = res.to_dict()
    del data["margins"]["v_rise_pu"]
    del data["limits"]["v_rise_max_pu"]
    back = HostingCapacity.from_dict(data)
    assert np.isnan(back.margins["v_rise_pu"][0])
