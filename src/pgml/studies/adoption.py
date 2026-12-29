"""Hosting capacity along adoption paths, and the probabilistic PV hosting capacity.

:func:`hosting_capacity` asks how much ONE new device at one bus can add.
:func:`adoption_hosting_capacity` asks how much new generation a grid takes when many
units are added in a given order: each path is a sequence of units ``(bus, power)``,
installed one after the other, and the search finds the total added power at which a
limit is first violated. :func:`pv_hosting_capacity` draws such paths at random (rooftop
PV units on the grid's connections, in random order, with sizes from a stated
distribution) and reports the distribution of the hosting capacity over them: the usual
stochastic hosting-capacity method of distribution planning.

Adoption path
-------------
A path is a sequence of units ``(node_id, p_w)`` with powers in W of three-phase SYSTEM
power (:mod:`pgml.studies.hosting`). The added power ``t`` (W, system) installs the
units in path order: with ``c_j`` the cumulative power of the first ``j`` units, unit
``j`` carries ``clip(t - c_{j-1}, 0, p_j)``, so the last unit of a partial installation
is installed in part and the total added power is exactly ``t``. Beyond the total
``T = c_n`` of the path, every unit is scaled by ``t / T``: penetration beyond one unit
per site grows every unit in proportion. The added power of every bus is therefore a
continuous, non-decreasing function of ``t``, which is what the bisection relies on.

The search is the one of :func:`hosting_capacity`: one inert device per bus that any
path uses is added to a copy of the grid, the base case is solved first, then a doubling
bracket from 1 kW and a lockstep bisection, one batched solve per step with scenario
``k`` = path ``k`` at its trial power. Base-case violations, non-convergence, binding
limits, margins and the memory-bounded slicing follow :mod:`pgml.studies.hosting`.

Probabilistic PV hosting capacity
---------------------------------
:func:`pv_hosting_capacity` with :class:`PVHostingConfig`:

1. **Operating point.** Every in-service load at ``load_share`` of its stored nominal
   (active and reactive power, per-phase nominals included; a load stored with a
   negative active nominal, i.e. net generation, draws nothing), every in-service
   generator and storage unit at zero: existing generation is removed.
2. **Connections.** Every in-service :class:`~pgml.schemas.grid_schema.Load` with a
   positive active nominal is one connection; its bus can receive one PV unit.
3. **Paths.** ``n_placements`` independent paths, each a random order of all connections
   with one unit per connection, the unit sizes drawn independently from a log-normal
   distribution (median ``unit_median_kwp``, log standard deviation ``unit_sigma_ln``,
   clipped to ``[unit_min_kwp, unit_max_kwp]``). A unit of ``s`` kWp injects
   ``feed_in_per_kwp * s`` kW at power factor ``power_factor``.
4. **Limits.** ``limits`` (default: a rise of at most 3 % over the operating point at
   every phase conductor, VDE-AR-N 4105, and 100 % of every line's ampacity and every
   transformer's rating; no absolute voltage band).
5. **Result.** The hosting capacity of a path is the installed PV in Wp at the first
   violation; the grid's hosting capacity is reported as the median and the
   ``quantile`` (default 5 %) over the paths, with the binding limit of every path.

The draw is reproducible: ``seed`` seeds a NumPy ``default_rng``; the same grid, config
and seed give the same paths.

Not differentiable: like :func:`hosting_capacity`, the search decides on feasibility and
runs without an autograd graph; results are host numpy arrays.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from pgml.errors import InputError
from pgml.schemas.grid_schema import (
    Generator,
    Grid,
    Load,
    Storage,
)
from pgml.simulation import SimulationConfig

from ._common import (
    base_operating_values,
    check_study,
    live_phases,
    resolve_complex_dtype,
)
from .hosting import _MARGIN_KEYS, _P_CEILING_W, _Study, _json_float, _search
from .limits import HostingLimits


def _rise_limits() -> HostingLimits:
    return HostingLimits(v_min_pu=None, v_max_pu=None, v_rise_max_pu=0.03)


@dataclass(frozen=True, eq=False)
class AdoptionHostingCapacity:
    """Result of :func:`adoption_hosting_capacity`: one entry per path.

    Attributes
    ----------
    paths:
        The paths as given: per path a tuple of ``(node_id, p_w)`` units (W, system
        power), in installation order.
    p_max_w:
        ``[K]`` float64, W (system power): the largest added power along each path at
        which every limit was verified; ``0`` when the base case does not converge, and
        exactly :attr:`p_cap_w` for a path that reached no limit.
    units_installed:
        ``[K]`` float64: units installed at ``p_max_w``, counting a partly installed unit
        by its fraction; above the path's length the scale factor times the length.
    binding:
        ``K`` dicts naming what stops each path at ``p_max_w``, the kinds of
        :class:`~pgml.studies.HostingCapacity` (``"voltage_rise"``, ``"line"``,
        ``"transformer"``, ``"voltage"``, ..., ``"convergence"``, ``"none"``).
    margins:
        ``{key: [K] float64}`` at ``p_max_w``, the keys of
        :class:`~pgml.studies.HostingCapacity`.
    iterations:
        ``[K]`` int64: power flows solved per path (base case excluded).
    p_cap_w:
        Search cap in W (system power).
    tol_w:
        ``[K]`` float64: bisection tolerance per path (W, system power).
    base_case_feasible:
        Whether the base operating point converges and keeps every limit.
    base_operating_point:
        ``"worst_case"``, ``"nameplate"`` or ``"custom"``.
    power_factor:
        Power factor of the added units (sign convention of :func:`hosting_capacity`).
    limits:
        The :class:`~pgml.studies.HostingLimits` that were checked.
    base_violations:
        Limit elements the base case violates (:class:`~pgml.studies.HostingCapacity`).
    """

    paths: tuple[tuple[tuple[int, float], ...], ...]
    p_max_w: np.ndarray
    units_installed: np.ndarray
    binding: tuple[dict, ...]
    margins: dict[str, np.ndarray]
    iterations: np.ndarray
    p_cap_w: float
    tol_w: np.ndarray
    base_case_feasible: bool
    base_operating_point: str
    power_factor: float
    limits: HostingLimits = field(default_factory=HostingLimits)
    base_violations: tuple[dict, ...] = ()

    @property
    def base_converged(self) -> bool:
        """Whether the base case has an operating point."""
        return not any(v.get("kind") == "convergence" for v in self.base_violations)

    def to_dict(self) -> dict:
        """JSON-ready dict (``"study": "adoption_hosting_capacity"``; ``NaN`` as ``None``).

        Keys: ``study``, ``paths`` (lists of ``[node_id, p_w]``), ``p_max_w``,
        ``units_installed``, ``binding``, ``margins``, ``iterations``, ``p_cap_w``,
        ``tol_w``, ``base_case_feasible``, ``base_violations``,
        ``base_operating_point``, ``power_factor``, ``limits``.
        """
        return {
            "study": "adoption_hosting_capacity",
            "paths": [[[int(n), float(p)] for n, p in path] for path in self.paths],
            "p_max_w": [float(x) for x in self.p_max_w],
            "units_installed": [float(x) for x in self.units_installed],
            "binding": [dict(b) for b in self.binding],
            "margins": {
                key: [_json_float(x) for x in self.margins[key]] for key in _MARGIN_KEYS
            },
            "iterations": [int(x) for x in self.iterations],
            "p_cap_w": float(self.p_cap_w),
            "tol_w": [_json_float(x) for x in self.tol_w],
            "base_case_feasible": bool(self.base_case_feasible),
            "base_violations": [dict(v) for v in self.base_violations],
            "base_operating_point": self.base_operating_point,
            "power_factor": float(self.power_factor),
            "limits": self.limits.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdoptionHostingCapacity":
        """Rebuild a result from :meth:`to_dict` output."""
        check_study(data, "adoption_hosting_capacity")

        def _arr(values) -> np.ndarray:
            return np.array(
                [np.nan if x is None else float(x) for x in values], dtype=np.float64
            )

        k = len(data["p_max_w"])
        return cls(
            paths=tuple(
                tuple((int(n), float(p)) for n, p in path) for path in data["paths"]
            ),
            p_max_w=_arr(data["p_max_w"]),
            units_installed=_arr(data["units_installed"]),
            binding=tuple(dict(b) for b in data["binding"]),
            margins={
                key: _arr(data["margins"].get(key, [None] * k)) for key in _MARGIN_KEYS
            },
            iterations=np.array(data["iterations"], dtype=np.int64),
            p_cap_w=float(data["p_cap_w"]),
            tol_w=_arr(data["tol_w"]),
            base_case_feasible=bool(data["base_case_feasible"]),
            base_violations=tuple(dict(v) for v in data["base_violations"]),
            base_operating_point=str(data["base_operating_point"]),
            power_factor=float(data["power_factor"]),
            limits=HostingLimits.from_dict(data["limits"]),
        )


class _Paths:
    """Unit tables of the paths: the added power of every device at a trial power."""

    def __init__(self, paths, device_of_node: Mapping[int, int], n_devices: int):
        self.device = [
            np.array([device_of_node[int(n)] for n, _ in path], dtype=np.int64)
            for path in paths
        ]
        self.size = [np.array([float(p) for _, p in path]) for path in paths]
        self.cum = [np.cumsum(s) for s in self.size]
        self.total = np.array([float(c[-1]) for c in self.cum])
        self.n_devices = n_devices

    def unit_powers(self, k: int, t: float) -> np.ndarray:
        """Power of every unit of path ``k`` at added power ``t`` (W, system)."""
        size, cum, total = self.size[k], self.cum[k], self.total[k]
        if t > total:
            return size * (t / total)
        return np.clip(t - (cum - size), 0.0, size)

    def units_installed(self, k: int, t: float) -> float:
        """Units installed at ``t``, a partial unit by its fraction (module docstring)."""
        size, total = self.size[k], self.total[k]
        if t > total:
            return float(size.size) * t / total
        return float((self.unit_powers(k, t) / size).sum())

    def __call__(self, trial_w: np.ndarray, cand: np.ndarray) -> np.ndarray:
        """``[B, D]`` added power of every device in each scenario (path at trial)."""
        out = np.zeros((int(trial_w.shape[0]), self.n_devices))
        for row, (t, k) in enumerate(zip(trial_w.tolist(), cand.tolist())):
            np.add.at(out[row], self.device[k], self.unit_powers(int(k), float(t)))
        return out


def _check_paths(grid: Grid, paths) -> list[tuple[tuple[int, float], ...]]:
    """Validated paths (known buses with a phase conductor, positive finite powers)."""
    nodes = {n.id: n for n in grid.nodes}
    out = []
    if not paths:
        raise InputError("paths must contain at least one path")
    for k, path in enumerate(paths):
        units = tuple((int(n), float(p)) for n, p in path)
        if not units:
            raise InputError(f"path {k} has no unit")
        for n, p in units:
            if n not in nodes:
                raise InputError(f"path {k} names unknown node {n}")
            if not live_phases(nodes[n].phases):
                raise InputError(f"path {k}: node {n} has no phase conductor")
            if not (math.isfinite(p) and p > 0.0):
                raise InputError(f"path {k}: unit power must be positive, got {p}")
        out.append(units)
    return out


def adoption_hosting_capacity(
    grid: Grid,
    paths: Sequence[Sequence[tuple[int, float]]],
    *,
    limits: Optional[HostingLimits] = None,
    base_operating_point=None,
    power_factor: float = 1.0,
    line_ampacity_a: Optional[Mapping[int, float]] = None,
    p_max_w: Optional[float] = None,
    tol_w: Optional[float] = None,
    rel_tol: float = 1.0e-3,
    config: Optional[SimulationConfig] = None,
    dtype: Union[str, torch.dtype] = torch.complex128,
    device: Optional[Union[str, torch.device]] = None,
) -> AdoptionHostingCapacity:
    """Largest new generation each adoption path can add within the limits.

    See :mod:`pgml.studies.adoption` for the path semantics and the search.

    Parameters
    ----------
    grid:
        Materialised :class:`~pgml.Grid`. Not modified.
    paths:
        ``K`` sequences of units ``(node_id, p_w)``: the bus and the active power in W
        (three-phase system power) of each unit, in installation order. Units of one
        bus add up; every unit is balanced over its bus's phase conductors.
    limits:
        :class:`~pgml.studies.HostingLimits`; ``None``: a voltage rise of at most 3 %
        over the base case (``v_rise_max_pu=0.03``) with 100 % line and transformer
        loading and no absolute voltage band.
    base_operating_point:
        As in :func:`hosting_capacity` (``None`` / ``"worst_case"``, ``"nameplate"`` or
        a mapping in stored units).
    power_factor:
        Power factor of the added units (convention of :func:`hosting_capacity`).
    line_ampacity_a:
        ``{branch_id: ampacity [A]}`` for lines whose rating the grid does not carry
        (or should not be used): it replaces :func:`~pgml.studies.branch_ratings` for
        the named lines; other lines keep their catalog rating.
    p_max_w:
        Search cap in W (system power); ``None``: doubling from 1 kW up to 1 TW.
    tol_w, rel_tol:
        Bisection tolerance in W (system power), else ``rel_tol`` of each path's upper
        bracket (default 0.1 %).
    config, dtype, device:
        As in :func:`hosting_capacity` (fundamental power flow by default).

    Returns
    -------
    AdoptionHostingCapacity
        One entry per path, in ``paths`` order.

    Raises
    ------
    InputError
        An empty path or set of paths, an unknown bus, a non-positive unit power, an
        invalid power factor, cap or tolerance, or a set ``config.operating_point``.
    """
    dtype = resolve_complex_dtype(dtype)
    limits = _rise_limits() if limits is None else limits
    config = SimulationConfig(calculation="power_flow") if config is None else config
    if config.operating_point is not None:
        raise InputError(
            "adoption_hosting_capacity: config.operating_point must be unset; pass the "
            "base case as base_operating_point."
        )
    if config.calculation != "power_flow":
        raise InputError("adoption_hosting_capacity solves the fundamental power flow")
    pf = float(power_factor)
    if not (0.0 < abs(pf) <= 1.0):
        raise InputError(f"power_factor must satisfy 0 < |pf| <= 1, got {pf}")
    if p_max_w is not None and not (math.isfinite(p_max_w) and p_max_w > 0.0):
        raise InputError(f"p_max_w must be a positive finite power, got {p_max_w}")
    if tol_w is not None and not (math.isfinite(tol_w) and tol_w > 0.0):
        raise InputError(f"tol_w must be a positive finite power, got {tol_w}")
    if not (math.isfinite(rel_tol) and 0.0 < rel_tol < 1.0):
        raise InputError(f"rel_tol must satisfy 0 < rel_tol < 1, got {rel_tol}")
    if isinstance(device, str):
        device = torch.device(device)

    checked = _check_paths(grid, paths)
    nodes = {n.id: n for n in grid.nodes}
    device_nodes = sorted({n for path in checked for n, _ in path})
    device_of_node = {n: j for j, n in enumerate(device_nodes)}
    plan = _Paths(checked, device_of_node, len(device_nodes))
    real = torch.empty((), dtype=dtype).real.dtype
    base_label, base_values = base_operating_values(
        grid, "generation", base_operating_point, real, device
    )
    n = len(checked)
    cap = float(p_max_w) if p_max_w is not None else _P_CEILING_W
    iterations = np.zeros(n, dtype=np.int64)

    with torch.no_grad():
        study = _Study(
            grid,
            device_nodes,
            [live_phases(nodes[nid].phases) for nid in device_nodes],
            direction="generation",
            limits=limits,
            base_values=base_values,
            power_factor=pf,
            harmonic_emission=None,
            config=config,
            dtype=dtype,
            device=device,
            line_ampacity_a=line_ampacity_a,
            plan=plan,
        )
        base = study.evaluate(np.zeros(1), np.zeros(1, dtype=np.int64))
        if not base.converged[0]:
            no_solution = {"kind": "convergence"}
            return AdoptionHostingCapacity(
                paths=tuple(checked),
                p_max_w=np.zeros(n),
                units_installed=np.zeros(n),
                binding=tuple(dict(no_solution) for _ in range(n)),
                margins={k: np.full(n, np.nan) for k in _MARGIN_KEYS},
                iterations=iterations,
                p_cap_w=cap,
                tol_w=np.full(n, np.nan),
                base_case_feasible=False,
                base_operating_point=base_label,
                power_factor=pf,
                limits=limits,
                base_violations=(dict(no_solution),),
            )
        base_violations = tuple(
            {**study.descs[j], "excess": float(base.excess[0, j])}
            for j in np.flatnonzero(base.excess[0] > 0.0)
        )
        study.set_base(base)
        lo, bracketed, lo_margins, hi_binding, tol = _search(
            study, base, n, cap, p_max_w, tol_w, iterations, rel_tol
        )

    binding = tuple(
        dict(hi_binding[k]) if bracketed[k] else {"kind": "none"} for k in range(n)
    )
    return AdoptionHostingCapacity(
        paths=tuple(checked),
        p_max_w=lo,
        units_installed=np.array(
            [plan.units_installed(k, float(lo[k])) for k in range(n)]
        ),
        binding=binding,
        margins=lo_margins,
        iterations=iterations,
        p_cap_w=cap,
        tol_w=tol,
        base_case_feasible=not base_violations,
        base_operating_point=base_label,
        power_factor=pf,
        limits=limits,
        base_violations=base_violations,
    )


# --------------------------------------------------------------------------- #
# Probabilistic PV hosting capacity
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PVHostingConfig:
    """Recipe of :func:`pv_hosting_capacity` (see :mod:`pgml.studies.adoption`).

    Attributes
    ----------
    n_placements:
        Random adoption paths per grid (default 32).
    load_share:
        Share of every load's stored nominal at the operating point (default 0.1: a
        summer-midday minimum load when the stored nominals are coincident peaks).
    unit_median_kwp, unit_sigma_ln, unit_min_kwp, unit_max_kwp:
        Log-normal PV unit size per connection: median [kWp], standard deviation of
        the natural logarithm, clip range [kWp] (defaults 8, 0.5, 2, 30).
    feed_in_per_kwp:
        Active power fed in per installed kWp, in kW (default 1.0: peak output).
    power_factor:
        Power factor of the PV units (default 1.0).
    limits:
        :class:`~pgml.studies.HostingLimits` (default: rise <= 3 % over the operating
        point, 100 % line and transformer loading, no absolute band).
    quantile:
        Lower quantile of the hosting capacity over the paths that is reported beside
        the median (default 0.05).
    rel_tol:
        Bisection tolerance relative to each path's upper bracket (default 0.005).
    seed:
        Seed of the path draw.
    """

    n_placements: int = 32
    load_share: float = 0.1
    unit_median_kwp: float = 8.0
    unit_sigma_ln: float = 0.5
    unit_min_kwp: float = 2.0
    unit_max_kwp: float = 30.0
    feed_in_per_kwp: float = 1.0
    power_factor: float = 1.0
    limits: HostingLimits = field(default_factory=_rise_limits)
    quantile: float = 0.05
    rel_tol: float = 0.005
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_placements < 1:
            raise InputError(f"n_placements must be >= 1, got {self.n_placements}")
        if not (0.0 <= self.load_share and math.isfinite(self.load_share)):
            raise InputError(f"load_share must be >= 0, got {self.load_share}")
        if not (0.0 < self.unit_min_kwp <= self.unit_median_kwp <= self.unit_max_kwp):
            raise InputError(
                "unit sizes must satisfy 0 < unit_min_kwp <= unit_median_kwp <= "
                "unit_max_kwp"
            )
        if not (self.unit_sigma_ln >= 0.0 and math.isfinite(self.unit_sigma_ln)):
            raise InputError(f"unit_sigma_ln must be >= 0, got {self.unit_sigma_ln}")
        if not (self.feed_in_per_kwp > 0.0 and math.isfinite(self.feed_in_per_kwp)):
            raise InputError("feed_in_per_kwp must be positive")
        if not (0.0 < abs(self.power_factor) <= 1.0):
            raise InputError("power_factor must satisfy 0 < |pf| <= 1")
        if not (0.0 < self.quantile < 0.5):
            raise InputError("quantile must satisfy 0 < quantile < 0.5")
        if not (0.0 < self.rel_tol < 1.0):
            raise InputError("rel_tol must satisfy 0 < rel_tol < 1")

    def to_dict(self) -> dict:
        """JSON-ready dict of the recipe (``limits`` as :meth:`HostingLimits.to_dict`)."""
        out = asdict(self)
        out["limits"] = self.limits.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PVHostingConfig":
        """Rebuild from :meth:`to_dict` output; absent keys take the defaults."""
        values = dict(data)
        if "limits" in values:
            values["limits"] = HostingLimits.from_dict(values["limits"])
        return cls(**values)


@dataclass(frozen=True, eq=False)
class PVHostingCapacity:
    """Result of :func:`pv_hosting_capacity`.

    Attributes
    ----------
    config:
        The :class:`PVHostingConfig` used.
    connections:
        ``(load_id, node_id)`` of every connection that can receive a unit.
    hc_wp:
        ``[K]`` float64: installed PV [Wp, three-phase system] at the limit, per path
        (``p_max_w / feed_in_per_kwp``).
    adoption:
        The underlying :class:`AdoptionHostingCapacity` (paths in W of feed-in, binding
        limits, margins).
    """

    config: PVHostingConfig
    connections: tuple[tuple[int, int], ...]
    hc_wp: np.ndarray
    adoption: AdoptionHostingCapacity

    @property
    def median_wp(self) -> float:
        """Median hosting capacity over the paths [Wp]."""
        return float(np.median(self.hc_wp))

    @property
    def low_wp(self) -> float:
        """The ``config.quantile`` hosting capacity over the paths [Wp]."""
        return float(np.quantile(self.hc_wp, self.config.quantile))

    @property
    def binding_kinds(self) -> tuple[str, ...]:
        """Kind of the binding limit of every path."""
        return tuple(str(b.get("kind")) for b in self.adoption.binding)

    def binding_shares(self) -> dict[str, float]:
        """Share of the paths stopped by each limit kind."""
        counts = Counter(self.binding_kinds)
        k = max(len(self.binding_kinds), 1)
        return {kind: n / k for kind, n in sorted(counts.items())}

    def to_dict(self) -> dict:
        """JSON-ready dict (``"study": "pv_hosting_capacity"``)."""
        return {
            "study": "pv_hosting_capacity",
            "config": self.config.to_dict(),
            "connections": [[int(a), int(n)] for a, n in self.connections],
            "hc_wp": [float(x) for x in self.hc_wp],
            "median_wp": self.median_wp,
            "low_wp": self.low_wp,
            "binding_shares": self.binding_shares(),
            "adoption": self.adoption.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PVHostingCapacity":
        """Rebuild a result from :meth:`to_dict` output."""
        check_study(data, "pv_hosting_capacity")
        return cls(
            config=PVHostingConfig.from_dict(data["config"]),
            connections=tuple((int(a), int(n)) for a, n in data["connections"]),
            hc_wp=np.array(data["hc_wp"], dtype=np.float64),
            adoption=AdoptionHostingCapacity.from_dict(data["adoption"]),
        )


def pv_connections(grid: Grid) -> list[tuple[int, int]]:
    """``(load_id, node_id)`` of every in-service load with a positive active nominal."""
    out = []
    for a in grid.appliances:
        if isinstance(a, Load) and a.in_service and _total(a.p_nom_w) > 0.0:
            out.append((int(a.id), int(a.node)))
    return out


def _total(value) -> float:
    if hasattr(value, "detach"):
        return float(value.detach().reshape(-1).sum())
    return float(value)


def minimum_load_operating_point(grid: Grid, load_share: float) -> dict:
    """Base mapping of the probabilistic study (stored units, see module docstring).

    Every in-service load at ``load_share`` of its stored nominal (zero for a negative
    active nominal), every in-service generator and storage unit at zero.
    """
    out: dict[int, dict] = {}
    for a in grid.appliances:
        if not a.in_service:
            continue
        if isinstance(a, Load):
            share = load_share if _total(a.p_nom_w) > 0.0 else 0.0
            entry = {
                "p_w": share * _total(a.p_nom_w),
                "q_var": share * _total(a.q_nom_var),
            }
            if a.p_nom_per_phase_w is not None:
                entry["p_per_phase_w"] = [share * float(x) for x in a.p_nom_per_phase_w]
            if a.q_nom_per_phase_var is not None:
                entry["q_per_phase_var"] = [
                    share * float(x) for x in a.q_nom_per_phase_var
                ]
            out[int(a.id)] = entry
        elif isinstance(a, (Generator, Storage)):
            out[int(a.id)] = {"p_w": 0.0, "q_var": 0.0}
    return out


def draw_pv_paths(
    connections: Sequence[tuple[int, int]], config: PVHostingConfig
) -> list[list[tuple[int, float]]]:
    """The ``n_placements`` random adoption paths (feed-in W per unit, system power)."""
    if not connections:
        raise InputError("the grid has no connection (no load with a positive nominal)")
    rng = np.random.default_rng(config.seed)
    nodes = np.array([n for _, n in connections], dtype=np.int64)
    paths = []
    for _ in range(config.n_placements):
        order = rng.permutation(nodes.size)
        kwp = np.clip(
            config.unit_median_kwp
            * np.exp(config.unit_sigma_ln * rng.standard_normal(nodes.size)),
            config.unit_min_kwp,
            config.unit_max_kwp,
        )
        w = kwp * 1.0e3 * config.feed_in_per_kwp
        paths.append([(int(nodes[i]), float(w[j])) for j, i in enumerate(order)])
    return paths


def pv_hosting_capacity(
    grid: Grid,
    config: Optional[PVHostingConfig] = None,
    *,
    line_ampacity_a: Optional[Mapping[int, float]] = None,
    sim_config: Optional[SimulationConfig] = None,
    dtype: Union[str, torch.dtype] = torch.complex128,
    device: Optional[Union[str, torch.device]] = None,
) -> PVHostingCapacity:
    """Probabilistic rooftop-PV hosting capacity of a grid (module docstring).

    Parameters
    ----------
    grid:
        Materialised :class:`~pgml.Grid` whose loads carry the nominals the operating
        point scales (e.g. coincident peaks). Not modified.
    config:
        :class:`PVHostingConfig`; ``None``: its defaults.
    line_ampacity_a:
        Ampacity of lines without a usable rating (:func:`adoption_hosting_capacity`).
    sim_config, dtype, device:
        Power-flow settings (:func:`adoption_hosting_capacity` ``config``, ``dtype``,
        ``device``).

    Returns
    -------
    PVHostingCapacity

    Raises
    ------
    InputError
        A grid without a connection, or the errors of :func:`adoption_hosting_capacity`.
    """
    config = PVHostingConfig() if config is None else config
    connections = pv_connections(grid)
    paths = draw_pv_paths(connections, config)
    result = adoption_hosting_capacity(
        grid,
        paths,
        limits=config.limits,
        base_operating_point=minimum_load_operating_point(grid, config.load_share),
        power_factor=config.power_factor,
        line_ampacity_a=line_ampacity_a,
        rel_tol=config.rel_tol,
        config=sim_config,
        dtype=dtype,
        device=device,
    )
    return PVHostingCapacity(
        config=config,
        connections=tuple(connections),
        hc_wp=result.p_max_w / config.feed_in_per_kwp,
        adoption=result,
    )


__all__ = [
    "AdoptionHostingCapacity",
    "PVHostingCapacity",
    "PVHostingConfig",
    "adoption_hosting_capacity",
    "draw_pv_paths",
    "minimum_load_operating_point",
    "pv_connections",
    "pv_hosting_capacity",
]
