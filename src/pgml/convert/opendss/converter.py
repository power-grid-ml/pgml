"""Pure conversion function: OpenDSS circuit (via opendssdirect) -> (Grid, id_map).

Conventions applied
-------------------
Unit conversion (OpenDSS engineering -> SI):

Lines
~~~~~
``Lines.RMatrix()`` returns the resistance matrix in Ohm per length-unit (per-length).
``Lines.XMatrix()`` returns the reactance matrix in Ohm per length-unit.
``Lines.CMatrix()`` returns the capacitance matrix in nF per length-unit.
``Lines.Length()``  returns the length in the line's length unit.
``Lines.Units()``   returns the unit code (0=none, 1=mi, 2=kft, 3=km, 4=m, 5=ft, 6=in, 7=cm).

When ``units == 0`` (none), length=1 and R/X are the TOTAL ohms for the branch;
otherwise R/X are per the stated length unit and must be multiplied by length to
get total ohms.

Conversion to our SI per-length schema::

    length_m        = length_in_unit * meters_per_unit
    R_total_ohm     = Rmatrix * length_in_unit       (Ohm)
    X_total_ohm     = Xmatrix * length_in_unit       (Ohm)
    C_total_F       = Cmatrix * length_in_unit * 1e-9  (F)
    r_per_m         = R_total_ohm / length_m         (Ohm/m)
    l_per_m         = X_total_ohm / (2*pi*f0) / length_m  (H/m)
    c_per_m         = C_total_F / length_m           (F/m)

Loads
~~~~~
``Loads.kW()``, ``Loads.kvar()``, ``Loads.kV()`` — total P/Q in kW/kVAR, kV L-N.
P in W = kW * 1e3; Q in VAR = kvar * 1e3.
Connection is read via ``dss.Loads.IsDelta()``:  ``True`` -> DELTA, ``False`` -> WYE.
Single-phase loads are placed on their real phase (bus suffix ``.k``); the
connection is WYE (L-N) as the default for a two-conductor single-phase load
following the OpenDSS convention (NeutralRules: grounded-wye path when phases=1).

``u_rated_v`` convention
~~~~~~~~~~~~~~~~~~~~~~~~
The system (line-to-line) nominal of a bus is recovered from OpenDSS ``Bus.kVBase()``,
which always returns ``BasekV_LL / sqrt(3)`` (line-to-neutral), regardless of the phase
count on the element that established the base voltage: ``U_LL = kVBase * sqrt(3) * 1000``.
Under ``THREE_PHASE`` the node stores that line-to-line value. Under
``SINGLE_PHASE_EQUIV`` the grid is one phase of the balanced system: ``build_node`` stores
``U_LL / sqrt(3)`` (``kVBase * 1000``, the schema's one-phase line-to-neutral rating), loads,
generators, storage, transformer ratings and control ratings are one third of the OpenDSS
kW/kvar/kVA, and impedances are unchanged. Every grid carries
``metadata.tags["phase_mode"]``; a grid without the tag predates the per-phase equivalent.

For the canonical IEEE 33-bus (single-phase positive-sequence circuit built with
``phases=1`` and ``basekv=12.66 kV``): ``kVBase = 7.31 kV``, the system nominal is
``12660 V`` (as in the pandapower reference) and the per-phase-equivalent node is 7309 V.
A genuinely one-phase OpenDSS circuit is read the same way (as one phase of a balanced
system fed with the line-to-line nominal), so its voltages agree per unit but its
absolute currents are the system's, not the one-phase circuit's.

``phase_mode`` controls the node/branch representation:

- ``SINGLE_PHASE_EQUIV`` (default): every node/branch is ``phases=(Phase.A,)``;
  lines carry 1x1 matrices (the ``[0][0]`` element of the DSS matrix). For the
  IEEE 33-bus circuit (single-phase elements with ``kVBase == kV_LL``) this
  matches the pandapower reference exactly.
- ``THREE_PHASE``: nodes carry their real DSS phases (incl. ``Phase.N`` when the
  bus has a neutral conductor); lines carry the full n×n matrices from
  ``Lines.RMatrix()/XMatrix()/CMatrix()``; sources become balanced 3-phase
  Thevenins; loads capture their ``IsDelta()`` connection and real phase placement.

Vsource (external network)
~~~~~~~~~~~~~~~~~~~~~~~~~~
R1/X1 are read via ``dss.Text.Command('? Vsource.<name>.r1')`` etc. (in Ohms).
The Vsource is converted to a :class:`~pgml.schemas.grid_schema.Source` with
Thevenin impedance = (R1, L=X1/(2*pi*f0)), and ``u_ref_v = BasekV * pu * 1e3`` V.

``BasekV`` semantics (verified empirically; NOT fully spelled out by the general
OpenDSS documentation, which describes ``basekv`` as line-to-line only):

- For a Vsource with ``phases>=3``, ``BasekV`` genuinely is the line-to-line
  nominal -- OpenDSS internally divides by ``sqrt(3)`` to get the solved
  line-to-neutral EMF, matching the documented convention.
- For a ``phases=1`` Vsource, OpenDSS uses ``BasekV`` DIRECTLY, unscaled, as
  the magnitude of the single conductor-pair EMF -- there is no internal
  ``sqrt(3)`` anywhere for a 1-phase source (confirmed by comparing the
  solved ``Bus.Voltages()`` magnitude to ``BasekV*pu`` for both a genuine
  line-to-neutral ``basekv`` and the legacy positive-sequence-equivalent
  style, where ``basekv`` is set to the ORIGINAL 3-phase system's
  line-to-line nominal, e.g. the IEEE 33-bus fixtures used throughout this
  test suite). Because ``u_ref_v = BasekV * pu * 1e3`` and (for the node
  voltage base) ``u_rated_v = kVBase() * sqrt(3) * 1e3`` both simply mirror
  whatever OpenDSS itself does with ``BasekV`` for the given phase count,
  NEITHER formula needs a phase-count branch: they are correct for a
  ``phases>=3`` source (recovering the L-L nominal) and for a ``phases=1``
  source (recovering the L-N/single-conductor EMF) alike. See
  ``docs/pgml/modeling/references/opendss/index.md`` and
  ``tests/convert/test_opendss_vsource_basekv.py`` for the empirical proof.

Phase convention
~~~~~~~~~~~~~~~~
For a single-phase positive-sequence circuit (phases=1 nodes, .1 suffix),
every node gets ``phases=(Phase.A,)``. The Y-bus row for Phase.A corresponds
to OpenDSS YNodeOrder entries ending in ".1".

Node ordering
~~~~~~~~~~~~~
Nodes are registered in the order they first appear in ``dss.Circuit.YNodeOrder()``
(which is the same order as the Y matrix rows/columns). This guarantees that our
``node_phase_index`` row ordering matches the DSS Y matrix ordering after the
alignment step.

Only in-service elements are converted. The converter assumes the circuit has been
solved (or at least ``Calcvoltagebases`` has been called) before calling ``to_grid``.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Literal, Optional

from pgml.assembly._params import node_voltage_magnitude
from pgml.convert._common import (
    IdCounter,
    LineTypeCatalog,
    PhaseMode,
    build_generator,
    build_line_from_matrices,
    build_load,
    build_node,
    build_source,
    build_storage,
    equivalent_power,
    equivalent_voltage,
    make_metadata,
    phases_for,
    resolve_converted_line_models,
    thevenin_from_z,
    warn_dropped_elements,
)
from pgml.convert._model_differences import OPENDSS, finalize_report
from pgml.convert._report import ConversionReport
from pgml.convert.opendss.centre_tap import CentreTappedUnit, read_centre_tapped_unit
from pgml.errors import ConversionError
from pgml.schemas.grid_schema import (
    CentreTap,
    Characteristic,
    ComplexTap,
    ConsumerType,
    EarthReturnModel,
    Grid,
    HarmonicComponent,
    HarmonicImpedance,
    LoadModel,
    Phase,
    Provenance,
    ShuntAppliance,
    SourceConvention,
    StaticSpectrum,
    SpectrumPoint,
    Transformer,
    VoltageRegulation,
    VoltVarControl,
    VoltVarVoltWattControl,
    VoltWattControl,
    WindingConnection,
    ZipCoefficients,
)

_logger = logging.getLogger("pgml")

# Length unit codes in opendssdirect -> meters per unit
_DSS_UNIT_TO_METERS: dict[int, float] = {
    0: 1.0,  # none (total values, length=1 by convention)
    1: 1609.344,  # miles
    2: 304.8,  # kft
    3: 1000.0,  # km
    4: 1.0,  # m
    5: 0.3048,  # ft
    6: 0.0254,  # in
    7: 0.01,  # cm
}

_PROVENANCE = Provenance(
    source_convention=SourceConvention.IMPEDANCE,
    notes=(
        "Converted from OpenDSS circuit (opendssdirect). "
        "Engineering units converted to SI. "
        "System voltages are recovered line-to-line (kVBase * sqrt(3) * 1000); the "
        "single-phase equivalent stores one phase (line-to-neutral, powers / 3). "
        "Load connection from IsDelta(); single-phase loads default to WYE (L-N)."
    ),
)

# sqrt(3): used to convert L-N kVBase -> L-L for every bus
_SQRT3 = math.sqrt(3.0)


def to_grid(
    dss: Any,
    *,
    phase_mode: PhaseMode = PhaseMode.SINGLE_PHASE_EQUIV,
    harmonic_line_model: Optional[str] = None,
    der_harmonics: bool = True,
    earth_return: Literal["pgml", "opendss"] = "pgml",
    centre_tapped: Literal["raise", "centre_tap", "two_winding"] = "raise",
    return_report: bool = False,
) -> tuple[Grid, dict[str, Any]]:
    """Convert the currently-loaded OpenDSS circuit to a :class:`~pgml.schemas.grid_schema.Grid`.

    Parameters
    ----------
    dss:
        The ``opendssdirect`` module (``import opendssdirect as dss;
        dss.Text.Command('Solve')``) with a circuit already loaded and solved
        (or ``Calcvoltagebases`` called).
    phase_mode:
        :class:`~pgml.convert._common.PhaseMode`. ``SINGLE_PHASE_EQUIV`` (default)
        selects the positive-sequence single-phase equivalent: every node/branch
        is ``phases=(Phase.A,)`` and lines carry 1x1 matrices. A coupled multiphase
        line uses the mean self term minus the mean mutual term; a native
        one-phase line retains its scalar impedance. ``THREE_PHASE`` emits the real DSS phases (incl.
        ``Phase.N`` for neutral conductors), full n×n line matrices, balanced
        3-phase Thevenin sources, and load ``connection`` from ``IsDelta()``.
    harmonic_line_model:
        Frequency-dependent line model written to every converted R/X line
        (``"sequence_aware"``, ``"positive_sequence"``, ``"naive"``, or ``"none"`` to
        leave the lines unresolved). ``None`` (default) takes the modeling defaults
        ``line.harmonic_model.three_phase`` / ``.single_phase``; the applied model is
        logged once. OpenDSS recomputes its own line constants at every harmonic and
        exports only the fundamental matrices, so the model that reproduces that
        frequency behaviour has to be chosen here.
    earth_return:
        What the sequence-aware lines use for the Carson earth-return correction
        that OpenDSS applies to every lumped line at harmonic orders
        (``R += Rg*(h-1)`` and ``X = h*(X - 0.5*KXg*ln h)`` on every matrix entry,
        with ``KXg = Xg / ln(658.5*sqrt(rho/f0))``). ``"pgml"`` (default) leaves the
        lines on the modeling defaults, whose coefficients are the physical metric
        Carson values, and reports each line's ``Rg``/``Xg``/``rho`` as a model
        difference with numbers. ``"opendss"`` writes every line's own values into
        :class:`~pgml.schemas.grid_schema.EarthReturnModel` (resistance and reactance
        coefficients per metre and hertz, the unguarded sub-linear reactance law when
        ``Xg > 0``, and ``r0_includes_earth_return=True`` because the stored matrix
        already carries the earth return at ``f0``) and switches the conductor skin
        effect off on those lines, so pgml reproduces OpenDSS's own frequency law
        for them. OpenDSS's defaults ``Rg=0.01805`` and
        ``Xg=0.155081`` are the 60 Hz Carson values in ohms per 1000 ft and are
        reinterpreted in each line's ``units``, so on a metric line they are 3.28
        times smaller than the physical value.

    der_harmonics:
        Import native Generator/PVSystem/Storage harmonic impedance and voltage
        spectra (default True). Supports one-phase WYE and three-phase WYE/DELTA.
        False explicitly requests fundamental-only DER conversion and omits both.
    centre_tapped:
        What to do with a split-phase service transformer, the single-phase
        three-winding unit of North-American feeders
        (``buses=(hv.3, lv.1.0, lv.0.2)``, two equal half secondaries in series).
        ``"raise"`` (default) refuses every three-winding transformer.
        ``"centre_tap"`` (``THREE_PHASE`` only) converts the unit faithfully to a
        :class:`~pgml.schemas.grid_schema.Transformer` with a
        :class:`~pgml.schemas.grid_schema.CentreTap` block: the secondary keeps its two
        legs ``X1``/``X2`` (and the neutral row when the centre tap is node 4), the
        centre tap is earthed solidly, and loads on either leg stay on their own leg.
        The primary impedance is split into one star branch per winding from
        ``XHL``/``XHT``/``XLT`` (see :mod:`pgml.convert.opendss.centre_tap`).
        ``"two_winding"`` (``SINGLE_PHASE_EQUIV`` only) is a structural substitution
        for per-phase studies, where a node has no legs: the unit becomes a plain
        two-winding single-phase transformer of the same kVA, primary coil voltage
        and ratio, whose secondary is one winding at the full ``2 * kV`` of a half
        winding; the unit's legs merge into the one secondary node, and its series
        impedance is the primary-to-full-secondary short-circuit impedance of the
        three-winding data. The substituted node keeps the rated voltage of a leg
        (120 V on a 240 V secondary), so only constant-power loads see the right
        per-unit voltage there; the leg-to-leg imbalance, the centre-tap current and
        the 120 V half-voltage level are not represented. Either value records the
        unit names in ``id_map["centre_tapped"]``, the count in
        ``grid.metadata.tags["centre_tapped_units"]`` and a report entry. A
        three-winding unit that is not of this shape raises under every value.
    return_report:
        Also return the :class:`~pgml.convert.ConversionReport` of this conversion
        as a third tuple element: every dropped element kind, every approximation
        and every default-model difference between OpenDSS and pgml that applies to
        this circuit, each with the setting that closes it. The report is logged
        either way.

    Returns
    -------
    tuple[Grid, dict]
        A ``(Grid, id_map)`` pair, or ``(Grid, id_map, ConversionReport)`` with
        ``return_report=True``.  ``Grid`` is the materialised schema object
        (no ``type_ref``).  ``id_map`` maps DSS element names to our schema ids:

        - ``"bus"``       -> ``{dss_bus_name_lower: Node.id}``
        - ``"line"``      -> ``{dss_line_name_lower: Line.id}``
        - ``"trafo"``     -> ``{dss_trafo_name_lower: Transformer.id}``
        - ``"load"``      -> ``{dss_load_name_lower: Load.id}``
        - ``"vsource"``   -> ``{dss_vsrc_name_lower: Source.id}``
        - ``"capacitor"`` -> ``{dss_cap_name_lower: ShuntAppliance.id}``
        - ``"reactor"``   -> ``{dss_reactor_name_lower: ShuntAppliance.id}``
        - ``"generator"`` -> ``{dss_gen_name_lower: Generator.id}``
        - ``"pvsystem"``  -> ``{dss_pv_name_lower: Generator.id}``
        - ``"storage"``   -> ``{dss_storage_name_lower: Storage.id}``
        - ``"slack_v_complex"`` -> complex slack voltage phasor (V; line-to-neutral under
          ``SINGLE_PHASE_EQUIV``, line-to-line under ``THREE_PHASE``)
          from the first Vsource, for ideal-slack mode.

    Notes
    -----
    - DSS bus and element names are normalised to lowercase.
    - Node ids are assigned in YNodeOrder sequence (bus.phase pairs,
      alphabetical in DSS's internal order) so our compact node-phase index
      matches the DSS Y-matrix row ordering for alignment in oracle tests.
    - ``Line``, ``Transformer``, ``Vsource``, ``Load``, ``Capacitor``,
      ``Reactor``, ``Generator``, ``PVSystem`` and ``Storage`` element types
      are handled; every other non-empty DSS element class (``Isource``,
      controls, monitors/meters, ...) triggers a WARNING naming the kind and
      count -- nothing is dropped silently (see :func:`warn_dropped_elements`).
      Two-winding ``Transformer`` elements convert to
      :class:`~pgml.schemas.grid_schema.Transformer` (winding 1 = HV/from,
      winding 2 = LV/to; solidly grounded wye or delta windings only).
      Three-winding transformers and zigzag windings raise
      :class:`~pgml.errors.ConversionError`, except the split-phase units that
      ``centre_tapped`` converts.
    - ``First()``/``Next()`` class iterators already skip DISABLED elements
      (verified empirically against opendssdirect 0.9.4); every element loop
      below therefore only ever sees in-service elements without an explicit
      ``CktElement.Enabled()`` check.
    - The system nominal of a bus is line-to-line (kVBase * sqrt(3) * 1000);
      ``build_node`` stores it as is under ``THREE_PHASE`` and divided by sqrt(3)
      (line-to-neutral, the schema's one-phase convention) under
      ``SINGLE_PHASE_EQUIV``, where appliance powers and ratings are also one
      third (``pgml.convert._common``).
    - A WYE ``Load``/``Generator``/``PVSystem``/``Storage`` reads its OWN resolved
      return conductor (``CktElement.NodeOrder()``) and carries it over as
      :attr:`~pgml.schemas.grid_schema.InjectionAppliance.return_path`
      (``"ground"``/``"neutral"``/``"auto"``) rather than applying one shared
      node-level rule, so two elements on the same four-wire bus can return
      differently, exactly as OpenDSS resolved them.
    - ``Capacitor``/``Reactor`` convert to a
      :class:`~pgml.schemas.grid_schema.ShuntAppliance`, WYE (solidly grounded) by
      default or DELTA when the DSS element is delta-connected (per-leg G/C from
      OpenDSS's own resolved per-leg ``Cuf``/``R``/``X``).
    - A ``Generator`` with ``model=3`` (constant P, constant ``|V|``) is a PV
      terminal and converts to a
      :class:`~pgml.schemas.grid_schema.Generator` carrying a
      :class:`~pgml.schemas.grid_schema.VoltageRegulation` block: ``Vpu`` becomes
      the setpoint (re-referred from the generator's own ``kV`` rating to the host
      node's rated voltage) and ``Maxkvar``/``Minkvar`` the reactive limits, which
      OpenDSS always resolves (from ``kVA`` and ``PF`` when not given). Every other
      ``model`` converts as a PQ injection. A DELTA-connected ``model=3`` generator
      raises :class:`~pgml.errors.ConversionError` (the regulated row pair is
      modelled for a WYE terminal).
    - A one-phase ``Load``/``Generator``/``PVSystem``/``Storage`` whose bus string names
      two phases (``bus.1.2``) is ONE phase-to-phase element in either connection
      (the second node of a one-phase wye element is its return terminal), and a
      single-terminal ``conn=delta`` ``Capacitor``/``Reactor`` on two phases is the
      same. It converts, under ``THREE_PHASE``, to a two-phase DELTA appliance on the
      two phases in OpenDSS's conductor order (the inverse of the OpenDSS exporter). A
      node with fewer than three phase rows that hosts one gets ``u_rated_ln_v`` (its
      stored line-to-neutral value) and ``u_rated_v`` as the phase-to-phase voltage; a
      voltage-dependent load whose ``kV`` is not that voltage is reported. A shunt's
      one OpenDSS leg is split over the two cyclic legs of pgml's two-phase delta
      shunt (half the admittance each, twice the inductance). Native DER harmonics
      raise for such an element. A neutral or ground return (``bus.1``, ``bus.1.0``,
      ``bus.1.4``) stays WYE; ``SINGLE_PHASE_EQUIV`` keeps its one-phase reading.
    - An open delta, a ``phases=2 conn=delta`` ``Load``, ``Generator``,
      ``PVSystem``, ``Storage``, ``Capacitor`` or ``Reactor``, raises
      :class:`~pgml.errors.ConversionError` in either ``phase_mode``: OpenDSS stamps
      two phase-to-phase legs on three conductors, while a two-phase DELTA appliance
      is one element. Split it into two one-leg delta elements in the source model.
    """
    f0_hz: float = float(dss.Solution.Frequency())
    two_pi_f0 = 2.0 * math.pi * f0_hz

    _id = IdCounter()
    report = ConversionReport(
        tool=OPENDSS,
        direction="import",
        options={
            "phase_mode": phase_mode,
            "harmonic_line_model": harmonic_line_model,
            "der_harmonics": der_harmonics,
        },
    )

    if earth_return not in ("pgml", "opendss"):
        raise ConversionError(
            f"earth_return must be 'pgml' or 'opendss', got {earth_return!r}"
        )
    if centre_tapped not in ("raise", "centre_tap", "two_winding"):
        raise ConversionError(
            "centre_tapped must be 'raise', 'centre_tap' or 'two_winding', "
            f"got {centre_tapped!r}"
        )
    if centre_tapped == "centre_tap" and phase_mode is not PhaseMode.THREE_PHASE:
        raise ConversionError(
            "centre_tapped='centre_tap' keeps the two legs of the secondary and needs "
            "phase_mode=THREE_PHASE; use 'two_winding' for the single-phase equivalent."
        )
    if (
        centre_tapped == "two_winding"
        and phase_mode is not PhaseMode.SINGLE_PHASE_EQUIV
    ):
        raise ConversionError(
            "centre_tapped='two_winding' merges the legs into one node and is only "
            "defined for phase_mode=SINGLE_PHASE_EQUIV; use 'centre_tap' for THREE_PHASE."
        )
    line_earth: dict[int, tuple[float, float, float]] = {}

    id_map: dict[str, Any] = {
        "bus": {},
        "line": {},
        "trafo": {},
        "load": {},
        "vsource": {},
        "capacitor": {},
        "reactor": {},
        "generator": {},
        "pvsystem": {},
        "storage": {},
        "centre_tapped": {},
        "slack_v_complex": None,
    }

    # ---------------------------------------------------------------------- #
    # 1. Nodes — register in YNodeOrder sequence                              #
    #    YNodeOrder entries are "BUSNAME.phase" (uppercase). We register      #
    #    one node per unique bus name (ignoring phases for now), then one     #
    #    (node_id, phase) per entry in YNodeOrder.                            #
    # ---------------------------------------------------------------------- #
    node_order = dss.Circuit.YNodeOrder()
    # Build: bus_name_lower -> Node.id (first occurrence wins)
    nodes: list = []
    bus_name_to_node_id: dict[str, int] = {}
    # Also track phases seen per bus
    bus_phases: dict[str, list[Phase]] = {}  # bus_name_lower -> ordered phases

    for entry in node_order:
        # entry: "BUSNAME.N" where N=1/2/3 (phase number)
        parts = entry.upper().split(".")
        bus_name_raw = parts[0].lower()
        phase_num = int(parts[1]) if len(parts) > 1 else 1

        phase = _phase_num_to_enum(phase_num)

        if bus_name_raw not in bus_phases:
            bus_phases[bus_name_raw] = []
        if phase not in bus_phases[bus_name_raw]:
            bus_phases[bus_name_raw].append(phase)

    # Now get rated voltage per bus from the circuit.
    # ``Bus.kVBase()`` always returns the line-to-neutral kV (BasekV / sqrt(3)),
    # regardless of the number of phases on the bus.  The pgml schema convention
    # (matching pandapower and pgm) stores the LINE-TO-LINE rated voltage so that
    # the const-Z load shunt formula ``y = conj(S) / u_rated_v^2`` is consistent
    # across all converters.  Therefore: ``u_rated_v = kVBase * sqrt(3) * 1000``.
    #
    # Rationale: OpenDSS sets ``kVBase = BasekV_LL / sqrt(3)`` internally for every
    # bus, so ``kVBase * sqrt(3) = BasekV_LL`` recovers the line-to-line nominal.
    # This applies equally to single-phase buses (e.g. IEEE 33-bus built with
    # ``basekv=12.66 kV, phases=1``): kVBase = 7.31 kV -> u_rated_v = 12660 V,
    # which matches the pandapower reference for the same circuit.
    for bus_name_lower, phases_list in bus_phases.items():
        node_id = _id.next()
        bus_name_to_node_id[bus_name_lower] = node_id

        dss.Circuit.SetActiveBus(bus_name_lower)
        kv_base_ln = dss.Bus.kVBase()  # L-N kV (always BasekV_LL / sqrt(3))
        # Recover line-to-line: u_rated_v = kVBase * sqrt(3) * 1000 V
        u_rated_v = kv_base_ln * _SQRT3 * 1_000.0

        native_phases = tuple(phases_list)
        nodes.append(
            build_node(
                id=node_id,
                name=bus_name_lower,
                u_rated_v=u_rated_v,
                mode=phase_mode,
                native_phases=native_phases,
            )
        )

    id_map["bus"] = dict(bus_name_to_node_id)
    node_by_id = {nd.id: nd for nd in nodes}

    # ---------------------------------------------------------------------- #
    # 2. Lines                                                                #
    # ---------------------------------------------------------------------- #
    branches: list = []
    line_types = LineTypeCatalog("opendss")

    ret = dss.Lines.First()
    while ret:
        line_name = dss.Lines.Name().lower()
        n_phases = dss.Lines.Phases()

        # Get bus connections (e.g. "bus0.1", "bus1.1")
        bus1_str = dss.Lines.Bus1().lower()  # "busname.phase"
        bus2_str = dss.Lines.Bus2().lower()

        from_bus_name, from_phases = _parse_bus_connection(bus1_str, n_phases)
        to_bus_name, to_phases = _parse_bus_connection(bus2_str, n_phases)

        # Skip lines whose buses are not in our node map
        if (
            from_bus_name not in bus_name_to_node_id
            or to_bus_name not in bus_name_to_node_id
        ):
            ret = dss.Lines.Next()
            continue

        line_id = _id.next()
        id_map["line"][line_name] = line_id

        # Get length and units
        length_in_unit = dss.Lines.Length()
        unit_code = dss.Lines.Units()
        meters_per_unit = _DSS_UNIT_TO_METERS.get(unit_code, 1.0)
        length_m = length_in_unit * meters_per_unit

        # Get R/X matrices (per length-unit)
        r_mat_flat = list(dss.Lines.RMatrix())  # Ohm/length-unit
        x_mat_flat = list(dss.Lines.XMatrix())  # Ohm/length-unit
        c_mat_flat = list(dss.Lines.CMatrix())  # nF/length-unit

        # Carson earth-return parameters, Ohm per length unit at the base frequency
        line_earth[line_id] = (
            float(dss.Lines.Rg()) / meters_per_unit,
            float(dss.Lines.Xg()) / meters_per_unit,
            float(dss.Lines.Rho()),
        )

        # Convert to total Ohm / H / F
        r_total = [v * length_in_unit for v in r_mat_flat]  # Ohm
        x_total = [v * length_in_unit for v in x_mat_flat]  # Ohm
        c_total_nf = [v * length_in_unit for v in c_mat_flat]  # nF

        # Convert to SI per-meter
        r_per_m_flat = [v / length_m for v in r_total]  # Ohm/m
        l_per_m_flat = [v / two_pi_f0 / length_m for v in x_total]  # H/m
        c_per_m_flat = [v * 1e-9 / length_m for v in c_total_nf]  # F/m

        if phase_mode is PhaseMode.SINGLE_PHASE_EQUIV:
            # Positive-sequence equivalent. A genuinely 1-phase DSS line (the
            # IEEE 33-bus oracle) keeps the exact [0][0] entry; a coupled
            # multi-phase line is reduced to its POSITIVE-SEQUENCE impedance
            # Z1 = Z_self - Z_mutual
            # (mean diagonal minus mean off-diagonal, applied independently to
            # R and L) rather than the self impedance alone -- using the self
            # entry ignores the mutual coupling entirely and overstates the
            # positive-sequence impedance. The same reduction applies to the
            # Maxwell C matrix; C's off-diagonals are negative (mutual
            # coupling reduces net charge), so C1 = C_self - C_mutual is
            # LARGER than C_self, which is the physically correct direction.
            r1 = _positive_sequence_scalar(r_per_m_flat, n_phases)
            l1 = _positive_sequence_scalar(l_per_m_flat, n_phases)
            c1 = _positive_sequence_scalar(c_per_m_flat, n_phases)
            r_mat = [[r1]]
            l_mat = [[l1]]
            c_mat = [[c1]]
            line_phases: tuple[Phase, ...] = phases_for(phase_mode)
            line_to_phases: Optional[tuple[Phase, ...]] = None
        else:
            # THREE_PHASE: emit the real n×n matrices from DSS. `to_phases` is
            # parsed independently from `bus2` -- a line whose two terminals
            # list their phase conductors in a DIFFERENT order (e.g.
            # `bus1=a.1.2.3 bus2=b.3.2.1`) is a genuine phase-transposing
            # connection; conductor k of the R/X/C matrix ties `from_phases[k]`
            # at `from_node` to `to_phases[k]` at `to_node` (the same
            # convention already used by Transformer windings; the assembly's
            # series-branch stamp (`_series_terminal_indices` in
            # `pgml.assembly.ybus`) already indexes the two terminals
            # independently, so no assembly change is needed for this case).
            r_mat = _flat_to_matrix(r_per_m_flat, n_phases)
            l_mat = _flat_to_matrix(l_per_m_flat, n_phases)
            c_mat = _flat_to_matrix(c_per_m_flat, n_phases)
            line_phases = phases_for(phase_mode, native=tuple(from_phases))
            line_to_phases = phases_for(phase_mode, native=tuple(to_phases))

        branches.append(
            line_types.rate(
                build_line_from_matrices(
                    id=line_id,
                    name=line_name,
                    from_node=bus_name_to_node_id[from_bus_name],
                    to_node=bus_name_to_node_id[to_bus_name],
                    phases=line_phases,
                    to_phases=line_to_phases,
                    length_m=length_m,
                    r_matrix=r_mat,
                    l_matrix=l_mat,
                    c_matrix=c_mat,
                    g_matrix=None,  # OpenDSS GMatrix is rare in distribution; omit
                    provenance=_PROVENANCE,
                ),
                float(dss.Lines.NormAmps()),
            )
        )

        ret = dss.Lines.Next()

    # ---------------------------------------------------------------------- #
    # 3. Transformers (two-winding, vector-group aware)                       #
    # ---------------------------------------------------------------------- #
    # Winding 1 = HV/from, winding 2 = LV/to (standard OpenDSS convention: the
    # convention also used by this converter's own live-oracle transformer
    # builder, `pgml.evaluation.oracles.opendss_oracle
    # ._build_circuit_with_real_transformer`). The leakage is referred to the
    # TO/LV coil (pgml's storage convention, see docs/pgml/modeling/
    # transformer.md and conventions.md sec. 2): OpenDSS's per-winding `%R`
    # and inter-winding `XHL` are per-unit (base-invariant) quantities on the
    # STANDARD line-to-line base, so
    #     R_ll_ohm = (%R_wdg1 + %R_wdg2)/100 * Z_base_LV
    #     X_ll_ohm = %XHL/100 * Z_base_LV,   Z_base_LV = kV_lv^2*1000/kVA
    # recovers the total leakage on that standard base -- valid whenever both
    # windings share one kVA rating (checked below; OpenDSS's own convention
    # places `XHL` on winding 1's kVA base, which coincides with winding 2's
    # when the two are equal). pgml stores the leakage referred to the ACTUAL
    # TO-side COIL, which is the same as the standard L-L base for a wye/
    # zigzag LV winding but 3x LARGER for a delta LV winding (a delta coil is
    # rated at the L-L voltage with 1/3 the per-phase kVA, so its natural
    # impedance base is `3*Z_base_LV`; see
    # `tests/reference/test_transformer_clock_matrix.py`'s `y_LL = 3*y_coil`
    # pin and docs/pgml/modeling/references/opendss/index.md sec. "Transformer
    # leakage"), so `R_lv_ohm/X_lv_ohm = 3*R_ll_ohm/X_ll_ohm` whenever the LV
    # winding is DELTA.
    #
    # Vector group / clock: OpenDSS has no explicit clock parameter -- its
    # `LeadLag` toggle only distinguishes the 30-degree Dy/Yd shift (verified
    # against a live solve: `Lag` -> the LV bus lags the HV bus by ~30 deg
    # (Dyn1, `shift_deg=30`); `Lead` -> LV leads by ~30 deg (Dyn11,
    # `shift_deg=330`)). A matching Yy/Dd pairing has no inherent phase shift
    # from `LeadLag` (clock 0 baseline). On top of that baseline, a winding
    # whose bus connection cyclically rotates the phase-conductor order (e.g.
    # `bus=lv.2.3.1.0`) contributes a further +-4 clock steps (verified
    # against a live solve, see `_cyclic_rotation_steps` and the "Cyclic
    # winding-bus rotation" paragraph of docs/pgml/modeling/conventions.md) --
    # this is how Dyn5,
    # YNd5, Yy4, etc. are converted even though OpenDSS has no explicit clock
    # field. The polarity-flip clocks {2, 6, 10} (e.g. Yy6/Dd6, the
    # 180-degree reversed-polarity group) need a genuinely reversed winding
    # construction that no bus wiring can express and are never produced
    # here.
    #
    # Grounding: OpenDSS's shorthand bus notation (no explicit
    # (n_phases+1)-th conductor, or an explicit trailing `.0`) solidly grounds
    # a wye winding's neutral; ONLY that case is converted
    # (`WindingConnection.WYE_GROUNDED`). An explicit non-zero neutral node
    # (a genuinely floating or impedance-grounded neutral) is out of scope
    # (pgml's transformer assembly models solid grounding only) and raises.
    # ---------------------------------------------------------------------- #
    asymmetric_halves: list[str] = []
    ret = dss.Transformers.First()
    while ret:
        trafo_name = dss.Transformers.Name().lower()
        n_wdg = dss.Transformers.NumWindings()
        if n_wdg == 3 and centre_tapped != "raise":
            unit = read_centre_tapped_unit(dss, trafo_name)
            if (
                unit.primary_bus not in bus_name_to_node_id
                or unit.secondary_bus not in bus_name_to_node_id
            ):
                ret = dss.Transformers.Next()
                continue
            if centre_tapped == "centre_tap" and unit.asymmetry > 1e-6:
                asymmetric_halves.append(trafo_name)
            trafo_id = _id.next()
            id_map["trafo"][trafo_name] = trafo_id
            id_map["centre_tapped"][trafo_name] = trafo_id
            branches.append(
                _centre_tapped_transformer(
                    unit,
                    trafo_id,
                    trafo_name,
                    bus_name_to_node_id,
                    phase_mode,
                    two_pi_f0,
                )
            )
            ret = dss.Transformers.Next()
            continue
        if n_wdg != 2:
            raise ConversionError(
                f"OpenDSS transformer '{trafo_name}' has {n_wdg} windings; "
                "only two-winding transformers are supported (a split-phase "
                "service transformer converts with the `centre_tapped` option)."
            )

        dss.Circuit.SetActiveElement(f"Transformer.{trafo_name}")
        n_phases = dss.CktElement.NumPhases()
        bus_names_raw = [b.lower() for b in dss.CktElement.BusNames()]
        if len(bus_names_raw) != 2:
            raise ConversionError(
                f"OpenDSS transformer '{trafo_name}': expected 2 terminals, "
                f"found {len(bus_names_raw)}."
            )

        wdg_kv: list[float] = []
        wdg_kva: list[float] = []
        wdg_pct_r: list[float] = []
        wdg_tap: list[float] = []
        wdg_is_delta: list[bool] = []
        for w in (1, 2):
            dss.Transformers.Wdg(w)
            wdg_kv.append(float(dss.Transformers.kV()))
            wdg_kva.append(float(dss.Transformers.kVA()))
            wdg_pct_r.append(float(dss.Transformers.R()))
            wdg_tap.append(float(dss.Transformers.Tap()))
            wdg_is_delta.append(bool(dss.Transformers.IsDelta()))
            # A per-winding neutral earthing impedance puts 3*Z_N in series with the
            # zero sequence. pgml stamps windings SOLIDLY grounded (its assembly
            # rejects a finite GroundingImpedance), so converting this silently would
            # understate the zero-sequence impedance of exactly the path the winding
            # topology opens. DSS defaults are `Rneut = -1` ("not set") and
            # `Xneut = 0`; an explicit `Rneut = 0` is solid grounding and converts.
            r_neut = float(dss.Transformers.Rneut())
            x_neut = float(dss.Transformers.Xneut())
            if r_neut > 0.0 or x_neut != 0.0:
                raise ConversionError(
                    f"OpenDSS transformer '{trafo_name}' winding {w} has a neutral "
                    f"earthing impedance (Rneut={r_neut:g} Ohm, Xneut={x_neut:g} "
                    "Ohm); pgml stamps transformer windings solidly grounded, so "
                    "this would silently drop 3*Z_N from the zero-sequence path. "
                    "Remove Rneut/Xneut (or set Rneut=0 Xneut=0 for a solidly "
                    "grounded neutral)."
                )
        xhl_pct = float(dss.Transformers.Xhl())

        dss.Text.Command(f"? Transformer.{trafo_name}.%noloadloss")
        noloadloss_pct = float(dss.Text.Result().strip() or 0.0)
        dss.Text.Command(f"? Transformer.{trafo_name}.%imag")
        imag_pct = float(dss.Text.Result().strip() or 0.0)
        dss.Text.Command(f"? Transformer.{trafo_name}.xrconst")
        xrconst_str = dss.Text.Result().strip().lower()
        harmonic_xr_constant = xrconst_str in ("yes", "true", "1")

        kva_from, kva_to = wdg_kva
        if not math.isclose(kva_from, kva_to, rel_tol=1e-6):
            raise ConversionError(
                f"OpenDSS transformer '{trafo_name}': winding kVA ratings "
                f"differ ({kva_from} vs {kva_to} kVA); differing per-winding "
                "power bases are not supported (the %R/%XHL per-unit values "
                "are only base-invariant when both windings share one kVA "
                "rating)."
            )
        s_rated_va = kva_to * 1_000.0

        kv_from, kv_to = wdg_kv
        u_rated_from_v = kv_from * 1_000.0
        u_rated_to_v = kv_to * 1_000.0

        # Total leakage on the standard line-to-line base, then referred to
        # the ACTUAL TO-side coil (3x for a delta LV winding -- see the
        # comment block above this loop).
        z_base_lv_ohm = (kv_to**2 * 1_000.0) / kva_to
        r_pct_total = wdg_pct_r[0] + wdg_pct_r[1]
        r_ll_ohm = r_pct_total / 100.0 * z_base_lv_ohm
        x_ll_ohm = xhl_pct / 100.0 * z_base_lv_ohm
        _lv_coil_factor = 3.0 if wdg_is_delta[1] else 1.0
        r_lv_ohm = r_ll_ohm * _lv_coil_factor
        x_lv_ohm = x_ll_ohm * _lv_coil_factor
        l_lv_h = x_lv_ohm / two_pi_f0

        # Magnetizing shunt, referred to the HV/from terminal (the schema's
        # convention). OpenDSS's two percentages are the REAL and IMAGINARY parts of
        # the core admittance separately, each in percent of the winding's base
        # admittance: `%noloadloss` -> G, `%imag` -> B. They are NOT a loss plus a
        # TOTAL no-load current (pandapower's `pfe_kw` + `i0_percent` convention,
        # where B = sqrt(I0^2 - G^2)), so no Pythagorean subtraction applies here.
        # Verified on a live `Yprim` difference (magnetizing on minus off): the
        # contribution is exactly `(%noloadloss + j*(-%imag))/100 * S/u^2` at the
        # LAST winding's terminal, for `%imag` above AND below `%noloadloss`.
        pfe_w = noloadloss_pct / 100.0 * s_rated_va
        g_m = pfe_w / (u_rated_from_v**2) if pfe_w > 0.0 else 0.0
        l_m: Optional[float] = None
        if imag_pct > 0.0:
            b_m = imag_pct / 100.0 * s_rated_va / (u_rated_from_v**2)
            if b_m > 0.0:
                l_m = 1.0 / (two_pi_f0 * b_m)

        from_bus_name, from_phase_list, from_grounded, from_rotation = (
            _parse_transformer_winding_bus(bus_names_raw[0], n_phases)
        )
        to_bus_name, to_phase_list, to_grounded, to_rotation = (
            _parse_transformer_winding_bus(bus_names_raw[1], n_phases)
        )
        if len(from_phase_list) != len(to_phase_list):
            raise ConversionError(
                f"OpenDSS transformer '{trafo_name}': the HV and LV windings "
                f"carry different phase counts ({len(from_phase_list)} vs "
                f"{len(to_phase_list)}); not supported."
            )

        if (
            from_bus_name not in bus_name_to_node_id
            or to_bus_name not in bus_name_to_node_id
        ):
            ret = dss.Transformers.Next()
            continue

        is_delta_from, is_delta_to = wdg_is_delta
        if is_delta_from:
            from_connection = WindingConnection.DELTA
        else:
            if not from_grounded:
                raise ConversionError(
                    f"OpenDSS transformer '{trafo_name}': the HV winding is an "
                    "ungrounded/impedance-grounded wye (explicit non-zero "
                    "neutral node); only solidly grounded wye and delta "
                    "windings are converted."
                )
            from_connection = WindingConnection.WYE_GROUNDED

        if is_delta_to:
            to_connection = WindingConnection.DELTA
        else:
            if not to_grounded:
                raise ConversionError(
                    f"OpenDSS transformer '{trafo_name}': the LV winding is an "
                    "ungrounded/impedance-grounded wye (explicit non-zero "
                    "neutral node); only solidly grounded wye and delta "
                    "windings are converted."
                )
            to_connection = WindingConnection.WYE_GROUNDED

        if is_delta_from != is_delta_to:
            # Dy / Yd pairing: OpenDSS's binary LeadLag toggle is the only
            # clock information available (verified empirically: `Lag` -> LV
            # lags HV by 30 deg; `Lead` -> LV leads HV by 30 deg).
            dss.Text.Command(f"? Transformer.{trafo_name}.leadlag")
            leadlag = dss.Text.Result().strip().lower()
            if leadlag in ("lag", "ansi", ""):
                base_shift_deg = 30.0
            elif leadlag in ("lead", "euro"):
                base_shift_deg = 330.0
            else:
                raise ConversionError(
                    f"OpenDSS transformer '{trafo_name}': unrecognized "
                    f"LeadLag value {leadlag!r}."
                )
        else:
            # Yy / Dd: `LeadLag` carries no clock information (clock 0
            # baseline; a further rotation is folded in below).
            base_shift_deg = 0.0

        # Fold any physical winding-bus rotation into the clock (see
        # `_cyclic_rotation_steps` and the "Cyclic winding-bus rotation"
        # paragraph of docs/pgml/modeling/conventions.md for the sign
        # convention, pinned against a live OpenDSS solve): a cyclic rotation of the FROM/HV
        # winding's bus conductor order contributes +120 deg per step, a
        # TO/LV winding rotation -120 deg per step, REGARDLESS of the Dy/Yd
        # `LeadLag` baseline above. This reaches every clock of the pairing's
        # correct parity except the polarity-flip clocks {2, 6, 10}, which no
        # bus-connection rotation can express (`_cyclic_rotation_steps`
        # already rejects the non-cyclic phase-conductor order such a group
        # would require, so this converter never silently produces one).
        shift_deg = (
            base_shift_deg + 120.0 * from_rotation - 120.0 * to_rotation
        ) % 360.0

        tap_from, tap_to = wdg_tap
        ratio_magnitude = tap_from / tap_to

        trafo_id = _id.next()
        id_map["trafo"][trafo_name] = trafo_id

        tx_from_phases = phases_for(phase_mode, native=tuple(from_phase_list))
        tx_to_phases = phases_for(phase_mode, native=tuple(to_phase_list))

        branches.append(
            Transformer(
                id=trafo_id,
                name=trafo_name,
                from_node=bus_name_to_node_id[from_bus_name],
                to_node=bus_name_to_node_id[to_bus_name],
                from_phases=tx_from_phases,
                to_phases=tx_to_phases,
                s_rated_va=equivalent_power(phase_mode, s_rated_va),
                u_rated_from_v=equivalent_voltage(phase_mode, u_rated_from_v),
                u_rated_to_v=equivalent_voltage(phase_mode, u_rated_to_v),
                from_connection=from_connection,
                to_connection=to_connection,
                series_resistance_ohm=r_lv_ohm,
                series_inductance_h=l_lv_h,
                magnetizing_conductance_s=g_m,
                magnetizing_inductance_h=l_m,
                tap=ComplexTap(ratio_magnitude=ratio_magnitude, shift_deg=shift_deg),
                harmonic_xr_constant=harmonic_xr_constant,
                provenance=_PROVENANCE,
            )
        )

        ret = dss.Transformers.Next()

    # ---------------------------------------------------------------------- #
    # 4. Vsources -> Source (Thevenin)                                        #
    # ---------------------------------------------------------------------- #
    appliances: list = []

    ret = dss.Vsources.First()
    while ret:
        vsrc_name = dss.Vsources.Name().lower()
        n_phases = dss.Vsources.Phases()
        basekv = dss.Vsources.BasekV()  # L-L kV
        pu = dss.Vsources.PU()
        angle_deg = dss.Vsources.AngleDeg()

        # Get bus name from circuit element
        dss.Circuit.SetActiveElement(f"Vsource.{vsrc_name}")
        bus_names_raw = dss.CktElement.BusNames()
        bus1_str = bus_names_raw[0].lower()  # first terminal (non-reference bus)
        src_bus_name, src_phases = _parse_bus_connection(bus1_str, n_phases)

        if src_bus_name not in bus_name_to_node_id:
            ret = dss.Vsources.Next()
            continue

        # Read R1/X1/R0/X0 via text command (the Vsources API doesn't expose them
        # directly). A DSS Vsource always carries all four: they are derived from
        # `MVAsc3`/`MVAsc1`/`X1R1`/`X0R0` (or set explicitly, or via `Z1`/`Z0`/
        # `puZ1`/`puZ0`), and the element's own Yprim is built from the
        # symmetric-component identity Zs=(Z0+2*Z1)/3, Zm=(Z0-Z1)/3 -- exactly the
        # identity `build_source` applies, so the per-phase matrix transfers 1:1.
        def _vsource_ohm(prop: str) -> float:
            dss.Text.Command(f"? Vsource.{vsrc_name}.{prop}")
            raw = dss.Text.Result().strip()
            return float(raw) if raw else 0.0

        r1_ohm = _vsource_ohm("r1")
        x1_ohm = _vsource_ohm("x1")
        r0_ohm = _vsource_ohm("r0")
        x0_ohm = _vsource_ohm("x0")
        r_s, l_s = thevenin_from_z(r1_ohm, x1_ohm, two_pi_f0)

        # A non-negligible Thevenin impedance is silently UNUSED under the
        # default ideal slack: `solve_power_flow`/`solve_harmonic`'s
        # `slack="ideal"` pins the bus voltage exactly at `u_ref_v` regardless
        # of R1/X1 (only `slack="norton"` folds the source's own Norton shunt
        # into Y_eff and lets its finite impedance actually load the bus).
        # Warn once per Vsource so a converted grid is not silently solved as
        # an ideal source when the DSS circuit specified a real one; the
        # threshold (1e-4 Ohm) sits comfortably above the near-zero (<=1e-6
        # Ohm) placeholder impedances this test suite's own "ideal slack"
        # fixtures use, and well below a physically meaningful source
        # impedance (DSS's own un-set Vsource default is ~0.02+j0.08 Ohm).
        if r1_ohm > 1.0e-4 or x1_ohm > 1.0e-4:
            _logger.warning(
                "OpenDSS Vsource '%s' has a non-negligible source impedance "
                '(R1=%.6g Ohm, X1=%.6g Ohm). pgml\'s default slack="ideal" '
                "(solve_power_flow/solve_harmonic) pins this bus's voltage "
                "exactly at u_ref_v regardless of R1/X1 -- pass "
                'slack="norton" instead to reproduce the finite-impedance '
                "Thevenin source.",
                vsrc_name,
                r1_ohm,
                x1_ohm,
            )

        # BasekV is the L-L nominal for a >=3-phase Vsource, but for a
        # phases=1 Vsource OpenDSS uses it DIRECTLY as the single
        # conductor-pair EMF (no internal sqrt(3) either way) -- see the
        # module docstring's "Vsource" section for the empirical basis. This
        # single formula is correct for both cases: it simply reproduces
        # whatever magnitude OpenDSS itself solves for at that bus.
        u_ref_v = basekv * pu * 1_000.0  # V

        if id_map["slack_v_complex"] is None:
            id_map["slack_v_complex"] = equivalent_voltage(
                phase_mode, u_ref_v
            ) * complex(
                math.cos(math.radians(angle_deg)),
                math.sin(math.radians(angle_deg)),
            )

        src_id = _id.next()
        id_map["vsource"][vsrc_name] = src_id

        native_src_phases = tuple(src_phases)
        appliances.append(
            build_source(
                id=src_id,
                name=vsrc_name,
                node=bus_name_to_node_id[src_bus_name],
                mode=phase_mode,
                u_ref_v=u_ref_v,
                u_angle_deg=angle_deg,
                r_ohm=r_s,
                l_h=l_s,
                native_phases=native_src_phases,
                r0_ohm=r0_ohm,
                x0_ohm=x0_ohm,
                two_pi_f0=two_pi_f0,
                element=f"OpenDSS Vsource '{vsrc_name}'",
                report=report,
            )
        )

        ret = dss.Vsources.Next()

    # ---------------------------------------------------------------------- #
    # 5. Loads                                                                #
    # ---------------------------------------------------------------------- #
    load_voltage_ranges: dict[tuple[float, float, float], list[str]] = {}
    ret = dss.Loads.First()
    while ret:
        load_name = dss.Loads.Name().lower()

        # Activate load element to get bus connection. `Loads.Phases()` is
        # the number of PHASE conductors (never includes the implicit/explicit
        # return conductor OpenDSS auto-appends to a WYE load's single
        # terminal); `_parse_appliance_bus_connection` resolves the return
        # conductor via `CktElement.NodeOrder()` (DSS's own bus-string
        # default-padding logic) rather than re-parsing the bus string.
        dss.Circuit.SetActiveElement(f"Load.{load_name}")
        n_phases = dss.CktElement.NumPhases()
        load_bus_name, load_phases, explicit_return = _parse_appliance_bus_connection(
            dss, n_phases
        )

        if load_bus_name not in bus_name_to_node_id:
            ret = dss.Loads.Next()
            continue

        p_w = dss.Loads.kW() * 1_000.0  # W total
        q_var = dss.Loads.kvar() * 1_000.0  # VAR total

        # Read load connection: IsDelta() returns True for delta, False for wye.
        # OpenDSS single-phase loads are always wye (L-N, two-conductor) per the
        # NeutralRules convention; delta requires at least 2 phases.
        is_delta = bool(dss.Loads.IsDelta())
        _refuse_open_delta(dss, "Load", load_name, n_phases, is_delta)
        # A one-phase element on two phase conductors is one phase-to-phase element,
        # whatever its connection keyword: a pgml two-phase DELTA appliance.
        one_leg = _one_leg_phases(dss, n_phases, phase_mode)
        if one_leg is not None:
            load_phases = list(one_leg)
            is_delta = True
            _rate_node_phase_to_phase(node_by_id[bus_name_to_node_id[load_bus_name]])
            if int(dss.Loads.Model()) != 1:
                _warn_one_leg_voltage_base(
                    dss,
                    "Load",
                    load_name,
                    node_by_id[bus_name_to_node_id[load_bus_name]],
                    report,
                )
        # DELTA needs >=2 phases (schema validator enforces this). A 1-phase load
        # flagged delta is a misconfiguration; treat it as WYE rather than let the
        # schema raise an error that does not point back to the converter.
        conn = (
            WindingConnection.DELTA
            if (is_delta and (n_phases >= 2 or one_leg is not None))
            else WindingConnection.WYE
        )
        if is_delta and n_phases < 2 and one_leg is None:
            _logger.info(
                "OpenDSS load %s is flagged delta but has a single phase; "
                "treating it as WYE (delta requires at least 2 phases).",
                load_name,
            )

        load_model, zip_coefficients = _resolve_load_model(dss, load_name, kind="Load")
        if int(dss.Loads.Model()) in (1, 5):
            bounds = tuple(
                float(_dss_query(dss, "Load", load_name, prop))
                for prop in ("Vminpu", "Vmaxpu", "Vlowpu")
            )
            load_voltage_ranges.setdefault(bounds, []).append(load_name)

        load_id = _id.next()
        id_map["load"][load_name] = load_id

        native_load_phases = tuple(load_phases)

        if phase_mode is PhaseMode.SINGLE_PHASE_EQUIV:
            # SINGLE_PHASE_EQUIV: collapse to phases=(A,), no connection stored.
            # Delta loads cannot be represented in 1-phase equivalent; log a note.
            if is_delta:
                _logger.info(
                    "OpenDSS delta load %s collapsed to single-phase equivalent "
                    "(SINGLE_PHASE_EQUIV cannot represent delta connection); "
                    "use THREE_PHASE to preserve the delta topology.",
                    load_name,
                )
            appliances.append(
                build_load(
                    id=load_id,
                    name=load_name,
                    node=bus_name_to_node_id[load_bus_name],
                    mode=phase_mode,
                    p_total_w=p_w,
                    q_total_var=q_var,
                    load_model=load_model,
                    zip_coefficients=zip_coefficients,
                )
            )
        else:
            # THREE_PHASE: emit real phases + connection.
            # Multi-phase balanced DSS loads (kW/kvar are the total, divided
            # equally by DSS internally) have no per-phase split; leave
            # p_per_phase_w=None so the assembly's symmetric/auto mode splits
            # the total equally.  Genuine per-phase imbalance in OpenDSS is
            # expressed via separate 1-phase Load objects (which naturally end
            # up on distinct phase rows through their bus suffix).
            load_obj = build_load(
                id=load_id,
                name=load_name,
                node=bus_name_to_node_id[load_bus_name],
                mode=phase_mode,
                p_total_w=p_w,
                q_total_var=q_var,
                connection=conn,
                native_phases=native_load_phases,
                load_model=load_model,
                zip_coefficients=zip_coefficients,
            )
            if not is_delta:
                rp = _resolve_wye_return_path(
                    bus_name=load_bus_name,
                    bus_phases=bus_phases,
                    explicit_return=explicit_return,
                )
                if rp != "auto":
                    load_obj.return_path = rp
            appliances.append(load_obj)

        ret = dss.Loads.Next()

    for (vmin, vmax, vlow), names in load_voltage_ranges.items():
        _logger.warning(
            "OpenDSS voltage-dependent load limits are not imported: %d "
            "constant-power/current load(s), including %s, have Vminpu=%g, "
            "Vmaxpu=%g and Vlowpu=%g. pgml applies the selected power/current "
            "law without these voltage limits; agreement outside the native "
            "range is not expected, including low-voltage constant-impedance "
            "fallback. Nominal P/Q values are preserved.",
            len(names),
            ", ".join(names[:5]),
            vmin,
            vmax,
            vlow,
        )
        report.approximated(
            "load.voltage_band",
            "OpenDSS reverts a constant-power/current load to constant impedance "
            "outside Vminpu..Vmaxpu (and below Vlowpu); pgml applies the load law "
            "at every voltage. Identical inside the band.",
            element_type="load",
            ids=names,
            affects=("fundamental", "unbalanced", "harmonic"),
            values={"vminpu": vmin, "vmaxpu": vmax, "vlowpu": vlow},
            announced=True,
        )

    # ---------------------------------------------------------------------- #
    # 6. Capacitors -> ShuntAppliance (WYE, solidly grounded only)             #
    # ---------------------------------------------------------------------- #
    # OpenDSS's `Capacitor` is a 2-terminal element whose 2nd terminal defaults
    # to the SAME bus, every conductor tied to the universal ground reference
    # (node 0) -- exactly pgml's WYE `ShuntAppliance` (a per-phase-to-GROUND shunt
    # anchored at one node). A DELTA capacitor collapses to a SINGLE terminal in
    # OpenDSS (phase-to-phase legs, no ground return): it converts to a DELTA
    # `ShuntAppliance` whose per-leg capacitance is OpenDSS's own resolved `Cuf`
    # (per-leg for a delta bank, verified live). A non-grounded / genuine 2-bus
    # terminal-2 reference is still skipped with a warning (unrepresentable).
    ret = dss.Capacitors.First()
    while ret:
        cap_name = dss.Capacitors.Name().lower()
        dss.Circuit.SetActiveElement(f"Capacitor.{cap_name}")
        n_phases = dss.CktElement.NumPhases()
        bus_name = dss.CktElement.BusNames()[0].split(".")[0].lower()

        if bus_name not in bus_name_to_node_id:
            ret = dss.Capacitors.Next()
            continue

        is_delta = _dss_query(dss, "Capacitor", cap_name, "conn").lower() == "delta"
        _refuse_open_delta(dss, "Capacitor", cap_name, n_phases, is_delta)
        one_leg = is_delta and _one_leg_phases(dss, n_phases, phase_mode) is not None
        if is_delta:
            phase_list = (
                list(_one_leg_phases(dss, n_phases, phase_mode))
                if one_leg
                else _shunt_phase_conductors(dss, n_phases)
            )
            connection = WindingConnection.DELTA
            if phase_list is None or len(phase_list) < 2:
                _logger.warning(
                    "OpenDSS Capacitor '%s' is DELTA-connected but does not present "
                    "the expected >=2 phase-to-phase legs -- this element is NOT "
                    "converted.",
                    cap_name,
                )
                ret = dss.Capacitors.Next()
                continue
        else:
            phase_list = _grounded_shunt_phases(dss, n_phases)
            connection = WindingConnection.WYE
            if phase_list is None:
                _logger.warning(
                    "OpenDSS Capacitor '%s' is not a solidly-grounded WYE shunt "
                    "(a non-grounded/2-bus terminal-2 reference) -- pgml's "
                    "ShuntAppliance models a phase-to-ground or phase-to-phase "
                    "shunt only; this element is NOT converted.",
                    cap_name,
                )
                ret = dss.Capacitors.Next()
                continue

        dss.Text.Command(f"? Capacitor.{cap_name}.Cuf")
        cuf_per_step = _parse_dss_float_array(dss.Text.Result())
        states = list(dss.Capacitors.States())
        c_per_phase_f = sum(cuf for cuf, on in zip(cuf_per_step, states) if on) * 1.0e-6
        if one_leg:
            # pgml's two-phase delta shunt stamps two cyclic legs between the same
            # pair; one OpenDSS leg is their sum, so each leg takes half.
            c_per_phase_f /= 2.0

        cap_id = _id.next()
        id_map["capacitor"][cap_name] = cap_id
        appliances.append(
            _build_shunt_appliance(
                id=cap_id,
                name=cap_name,
                node=bus_name_to_node_id[bus_name],
                mode=phase_mode,
                native_phases=tuple(phase_list),
                conductance_s=0.0,
                capacitance_f=c_per_phase_f,
                connection=connection,
            )
        )
        ret = dss.Capacitors.Next()

    # ---------------------------------------------------------------------- #
    # 7. Reactors -> ShuntAppliance (WYE, solidly grounded only)               #
    # ---------------------------------------------------------------------- #
    # A shunt Reactor is a genuine series R+X branch, but OpenDSS's OWN
    # default (2nd terminal grounded) makes a series impedance-to-GROUND
    # electrically identical to a shunt ADMITTANCE Y=1/(R+jX) to ground (there
    # is no "series vs shunt" distinction when one end is the fixed-zero
    # ground reference) -- so it converts to `ShuntAppliance` the same way a
    # Capacitor does, with G=Re(Y), C=Im(Y)/(2*pi*f0). This ALSO covers the
    # "grounding reactor" idiom used to tie a floating neutral conductor to
    # ground (`bus1=busname.k.0`, phases=1): OpenDSS resolves the single bus
    # string into `bus1=busname.k` / `bus2=busname.0` because no `bus2=` was
    # given, which `_grounded_shunt_phases` recognises the same way.
    #
    # The reactance is carried by `ShuntAppliance.inductance_h` (stamp term
    # `1/(j*2*pi*h*f0*L)`), so the susceptance magnitude correctly FALLS as `1/h`
    # instead of rising with `h` as a fixed-capacitance representation would. An
    # OpenDSS Reactor is a SERIES R+jX branch, and its frequency behaviour is
    # `1/(R + j*h*X)`; pgml's shunt primitive is the parallel form
    # `G + 1/(j*2*pi*h*f0*L) + j*2*pi*h*f0*C`, so the two agree exactly when `R = 0`
    # (the usual case, and OpenDSS's own default) and differ in the LOSS term only when
    # `R > 0`: the parallel conductance stays flat where the series one decays as
    # `1/h^2`. That case is converted as the `f0`-equivalent parallel pair with a
    # warning, because |Y| is then dominated by the conductance at high orders.
    ret = dss.Reactors.First()
    while ret:
        reactor_name = dss.Reactors.Name().lower()
        dss.Circuit.SetActiveElement(f"Reactor.{reactor_name}")
        n_phases = dss.CktElement.NumPhases()
        bus_name = dss.CktElement.BusNames()[0].split(".")[0].lower()

        if bus_name not in bus_name_to_node_id:
            ret = dss.Reactors.Next()
            continue

        is_delta = _dss_query(dss, "Reactor", reactor_name, "conn").lower() == "delta"
        _refuse_open_delta(dss, "Reactor", reactor_name, n_phases, is_delta)
        one_leg = is_delta and _one_leg_phases(dss, n_phases, phase_mode) is not None
        if is_delta:
            phase_list = (
                list(_one_leg_phases(dss, n_phases, phase_mode))
                if one_leg
                else _shunt_phase_conductors(dss, n_phases)
            )
            connection = WindingConnection.DELTA
            if phase_list is None or len(phase_list) < 2:
                _logger.warning(
                    "OpenDSS Reactor '%s' is DELTA-connected but does not present "
                    "the expected >=2 phase-to-phase legs -- this element is NOT "
                    "converted.",
                    reactor_name,
                )
                ret = dss.Reactors.Next()
                continue
        else:
            phase_list = _grounded_shunt_phases(dss, n_phases)
            connection = WindingConnection.WYE
            if phase_list is None:
                _logger.warning(
                    "OpenDSS Reactor '%s' is not a solidly-grounded WYE shunt "
                    "(a non-grounded/2-bus terminal-2 reference) -- pgml's "
                    "ShuntAppliance models a phase-to-ground or phase-to-phase "
                    "shunt only; this element is NOT converted.",
                    reactor_name,
                )
                ret = dss.Reactors.Next()
                continue

        r_ohm = float(dss.Reactors.R())
        x_ohm = float(dss.Reactors.X())
        r_mat = list(dss.Reactors.Rmatrix())
        x_mat = list(dss.Reactors.Xmatrix())
        if n_phases > 1 and (
            len(r_mat) == n_phases * n_phases or len(x_mat) == n_phases * n_phases
        ):
            _logger.warning(
                "OpenDSS Reactor '%s' specifies an explicit coupled "
                "Rmatrix/Xmatrix; only an uncoupled (scalar R/X, diagonal) "
                "shunt reactor is converted -- this element is NOT converted.",
                reactor_name,
            )
            ret = dss.Reactors.Next()
            continue

        z_ohm = complex(r_ohm, x_ohm)
        g_scalar, c_scalar, l_scalar = 0.0, 0.0, None
        if z_ohm != 0.0:
            y_s = 1.0 / z_ohm  # = G_eq + j*B_eq at f0
            g_scalar = y_s.real
            if y_s.imag > 0.0:  # net capacitive: B = 2*pi*f0*C
                c_scalar = y_s.imag / two_pi_f0
            elif y_s.imag < 0.0:  # net inductive: B = -1/(2*pi*f0*L)
                l_scalar = -1.0 / (two_pi_f0 * y_s.imag)
            if r_ohm != 0.0 and x_ohm != 0.0:
                _logger.warning(
                    "OpenDSS Reactor '%s' has R=%g and X=%g in SERIES; pgml's shunt "
                    "primitive is the parallel G/L/C form, so the conversion is the "
                    "equivalent parallel pair at f0 (exact at the fundamental). Above "
                    "it the susceptance trend is right but the LOSS term stays flat "
                    "where a series R+jX branch decays as 1/h^2 -- at X/R=%.3g the "
                    "admittance magnitude differs noticeably from OpenDSS's by h=13. "
                    "Use R=0 for an exact harmonic representation.",
                    reactor_name,
                    r_ohm,
                    x_ohm,
                    abs(x_ohm / r_ohm),
                )

        if one_leg:
            # see the Capacitor above: one OpenDSS leg is the sum of two pgml legs
            g_scalar /= 2.0
            c_scalar /= 2.0
            if l_scalar is not None:
                l_scalar *= 2.0

        reactor_id = _id.next()
        id_map["reactor"][reactor_name] = reactor_id
        appliances.append(
            _build_shunt_appliance(
                id=reactor_id,
                name=reactor_name,
                node=bus_name_to_node_id[bus_name],
                mode=phase_mode,
                native_phases=tuple(phase_list),
                conductance_s=g_scalar,
                capacitance_f=c_scalar,
                inductance_h=l_scalar,
                connection=connection,
            )
        )
        ret = dss.Reactors.Next()

    # ---------------------------------------------------------------------- #
    # 8. Generators -> Generator (generation-positive PQ injection)           #
    # ---------------------------------------------------------------------- #
    ret = dss.Generators.First()
    while ret:
        gen_name = dss.Generators.Name().lower()
        dss.Circuit.SetActiveElement(f"Generator.{gen_name}")
        n_phases = dss.CktElement.NumPhases()
        gen_bus_name, gen_phases, explicit_return = _parse_appliance_bus_connection(
            dss, n_phases
        )

        if gen_bus_name not in bus_name_to_node_id:
            ret = dss.Generators.Next()
            continue

        is_delta = bool(dss.Generators.IsDelta())
        _refuse_open_delta(dss, "Generator", gen_name, n_phases, is_delta)
        one_leg = _one_leg_phases(dss, n_phases, phase_mode)
        if one_leg is not None:
            gen_phases = list(one_leg)
            is_delta = True
            _rate_node_phase_to_phase(node_by_id[bus_name_to_node_id[gen_bus_name]])
        conn = (
            WindingConnection.DELTA
            if (is_delta and (n_phases >= 2 or one_leg is not None))
            else WindingConnection.WYE
        )
        if is_delta and n_phases < 2 and one_leg is None:
            _logger.info(
                "OpenDSS generator %s is flagged delta but has a single "
                "phase; treating it as WYE (delta requires at least 2 "
                "phases).",
                gen_name,
            )

        p_w = float(dss.Generators.kW()) * 1_000.0
        q_var = float(dss.Generators.kvar()) * 1_000.0

        node = node_by_id[bus_name_to_node_id[gen_bus_name]]
        regulation = _generator_voltage_regulation(
            dss,
            gen_name,
            n_phases=n_phases,
            node=node,
            connection=conn,
        )
        if regulation is not None:
            q_var = 0.0  # a regulating machine's reactive power is solved, not set

        gen_id = _id.next()
        id_map["generator"][gen_name] = gen_id
        gen_obj = build_generator(
            id=gen_id,
            name=gen_name,
            node=bus_name_to_node_id[gen_bus_name],
            mode=phase_mode,
            p_total_w=p_w,
            q_total_var=q_var,
            connection=conn,
            native_phases=tuple(gen_phases),
            voltage_regulation=regulation,
        )
        if phase_mode is PhaseMode.THREE_PHASE and not is_delta:
            rp = _resolve_wye_return_path(
                bus_name=gen_bus_name,
                bus_phases=bus_phases,
                explicit_return=explicit_return,
            )
            if rp != "auto":
                gen_obj.return_path = rp
        if der_harmonics:
            gen_obj.harmonic_impedance, gen_obj.spectrum = _der_harmonic_model(
                dss,
                "Generator",
                gen_name,
                n_phases,
                conn,
                phase_mode,
                f0_hz,
                one_leg=one_leg is not None,
            )
        appliances.append(gen_obj)
        ret = dss.Generators.Next()

    # ---------------------------------------------------------------------- #
    # 9. PVSystems -> Generator (consumer_type="pv")                          #
    # ---------------------------------------------------------------------- #
    # `PVsystems.kW()`/`.kvar()` report the PRESENT solved output (after the
    # Pmpp/irradiance/pf/kVA-limit derating OpenDSS itself applies), so no
    # extra derating arithmetic is needed here -- reading the present output
    # is the same "snapshot" convention used for a Storage element's present
    # kW/kvar below.
    ret = dss.PVsystems.First()
    while ret:
        pv_name = dss.PVsystems.Name().lower()
        dss.Circuit.SetActiveElement(f"PVSystem.{pv_name}")
        n_phases = dss.CktElement.NumPhases()
        pv_bus_name, pv_phases, explicit_return = _parse_appliance_bus_connection(
            dss, n_phases
        )

        if pv_bus_name not in bus_name_to_node_id:
            ret = dss.PVsystems.Next()
            continue

        is_delta = _dss_query(dss, "PVSystem", pv_name, "conn").lower() == "delta"
        _refuse_open_delta(dss, "PVSystem", pv_name, n_phases, is_delta)
        one_leg = _one_leg_phases(dss, n_phases, phase_mode)
        if one_leg is not None:
            pv_phases = list(one_leg)
            is_delta = True
            _rate_node_phase_to_phase(node_by_id[bus_name_to_node_id[pv_bus_name]])
        conn = (
            WindingConnection.DELTA
            if (is_delta and (n_phases >= 2 or one_leg is not None))
            else WindingConnection.WYE
        )

        p_w = float(dss.PVsystems.kW()) * 1_000.0
        q_var = float(dss.PVsystems.kvar()) * 1_000.0

        pv_id = _id.next()
        id_map["pvsystem"][pv_name] = pv_id
        pv_obj = build_generator(
            id=pv_id,
            name=pv_name,
            node=bus_name_to_node_id[pv_bus_name],
            mode=phase_mode,
            p_total_w=p_w,
            q_total_var=q_var,
            connection=conn,
            native_phases=tuple(pv_phases),
            consumer_type=ConsumerType.PV,
        )
        if phase_mode is PhaseMode.THREE_PHASE and not is_delta:
            rp = _resolve_wye_return_path(
                bus_name=pv_bus_name,
                bus_phases=bus_phases,
                explicit_return=explicit_return,
            )
            if rp != "auto":
                pv_obj.return_path = rp
        if der_harmonics:
            pv_obj.harmonic_impedance, pv_obj.spectrum = _der_harmonic_model(
                dss,
                "PVSystem",
                pv_name,
                n_phases,
                conn,
                phase_mode,
                f0_hz,
                one_leg=one_leg is not None,
            )
        appliances.append(pv_obj)
        ret = dss.PVsystems.Next()

    # ---------------------------------------------------------------------- #
    # 10. Storages -> Storage (signed, discharge-positive PQ injection)       #
    # ---------------------------------------------------------------------- #
    # `build_storage` applies the per-phase-equivalent scaling like `build_load` and
    # `build_generator`; connection and return path are added here for abc. `kW`/`kvar` are read via text query (present output; DSS's own
    # sign convention already matches the schema's discharge-positive /
    # charge-negative one -- verified empirically: `state=DISCHARGING` reads a
    # positive `kW`, `state=CHARGING` reads a negative one).
    ret = dss.Storages.First()
    while ret:
        bat_name = dss.Storages.Name().lower()
        dss.Circuit.SetActiveElement(f"Storage.{bat_name}")
        n_phases = dss.CktElement.NumPhases()
        bat_bus_name, bat_phases, explicit_return = _parse_appliance_bus_connection(
            dss, n_phases
        )

        if bat_bus_name not in bus_name_to_node_id:
            ret = dss.Storages.Next()
            continue

        is_delta = _dss_query(dss, "Storage", bat_name, "conn").lower() == "delta"
        _refuse_open_delta(dss, "Storage", bat_name, n_phases, is_delta)
        one_leg = _one_leg_phases(dss, n_phases, phase_mode)
        if one_leg is not None:
            bat_phases = list(one_leg)
            is_delta = True
            _rate_node_phase_to_phase(node_by_id[bus_name_to_node_id[bat_bus_name]])
        conn = (
            WindingConnection.DELTA
            if (is_delta and (n_phases >= 2 or one_leg is not None))
            else WindingConnection.WYE
        )

        p_w = float(_dss_query(dss, "Storage", bat_name, "kW") or 0.0) * 1_000.0
        q_var = float(_dss_query(dss, "Storage", bat_name, "kvar") or 0.0) * 1_000.0
        kwh_rated = float(_dss_query(dss, "Storage", bat_name, "kWhrated") or 0.0)
        kw_rated = float(_dss_query(dss, "Storage", bat_name, "kWrated") or 0.0)
        pct_stored = float(_dss_query(dss, "Storage", bat_name, "%stored") or 0.0)
        pct_reserve = float(_dss_query(dss, "Storage", bat_name, "%reserve") or 0.0)
        pct_eff_charge = float(
            _dss_query(dss, "Storage", bat_name, "%EffCharge") or 100.0
        )
        pct_eff_discharge = float(
            _dss_query(dss, "Storage", bat_name, "%EffDischarge") or 100.0
        )

        bat_id = _id.next()
        id_map["storage"][bat_name] = bat_id

        storage_kwargs: dict[str, Any] = {
            "soc_min": max(0.0, min(1.0, pct_reserve / 100.0)),
            "efficiency_charge": max(1.0e-6, min(1.0, pct_eff_charge / 100.0)),
            "efficiency_discharge": max(1.0e-6, min(1.0, pct_eff_discharge / 100.0)),
            "consumer_type": ConsumerType.BATTERY,
        }
        energy_capacity_wh = None
        if kwh_rated > 0.0:
            energy_capacity_wh = kwh_rated * 1_000.0
            storage_kwargs["soc"] = max(0.0, min(1.0, pct_stored / 100.0))
        p_rated_w = kw_rated * 1_000.0 if kw_rated > 0.0 else None

        if phase_mode is not PhaseMode.SINGLE_PHASE_EQUIV:
            storage_kwargs["connection"] = conn
            if not is_delta:
                rp = _resolve_wye_return_path(
                    bus_name=bat_bus_name,
                    bus_phases=bus_phases,
                    explicit_return=explicit_return,
                )
                if rp != "auto":
                    storage_kwargs["return_path"] = rp

        if der_harmonics:
            impedance, spectrum = _der_harmonic_model(
                dss,
                "Storage",
                bat_name,
                n_phases,
                conn,
                phase_mode,
                f0_hz,
                one_leg=one_leg is not None,
            )
            storage_kwargs.update(harmonic_impedance=impedance, spectrum=spectrum)
        appliances.append(
            build_storage(
                id=bat_id,
                name=bat_name,
                node=bus_name_to_node_id[bat_bus_name],
                mode=phase_mode,
                p_total_w=p_w,
                q_total_var=q_var,
                native_phases=tuple(bat_phases),
                energy_capacity_wh=energy_capacity_wh,
                p_rated_w=p_rated_w,
                **storage_kwargs,
            )
        )
        ret = dss.Storages.Next()

    # ---------------------------------------------------------------------- #
    # 11. InvControl -> inverter control laws on the controlled DER            #
    # ---------------------------------------------------------------------- #
    _import_inv_controls(dss, id_map, nodes, appliances, report, phase_mode)
    if id_map["pvsystem"]:
        report.approximated(
            "pvsystem.snapshot",
            "PVSystems are imported at their present solved output (irradiance, "
            "temperature and Pmpp derating applied by OpenDSS, kW/kvar as solved); "
            "a different irradiance needs a new p_nom_w.",
            element_type="pvsystem",
            ids=list(id_map["pvsystem"]),
            affects=(),
        )

    # ---------------------------------------------------------------------- #
    # 12. Elements the converter does NOT read: fail loud, never silently   #
    #     wrong. Every DSS circuit element (`Circuit.AllElementNames()`,     #
    #     `"ClassName.elementname"`) whose class is not one of the ones      #
    #     handled above triggers a WARNING naming the kind and count --      #
    #     e.g. `Isource`, `Monitor`, `EnergyMeter`, `RegControl`, `CapControl`,
    #     `StorageController`, `Fault`, `Relay`, `Recloser`, `Fuse`,         #
    #     `Sensor` (`InvControl` is read in step 11; its unmapped modes are  #
    #     reported there). A 3-winding `Transformer` is NOT counted here --  #
    #     it is converted (`centre_tapped`) or raises `ConversionError`      #
    #     above (a hard scope boundary, not a silent drop).                  #
    # ---------------------------------------------------------------------- #
    _handled_dss_classes = {
        "vsource",
        "line",
        "load",
        "transformer",
        "capacitor",
        "reactor",
        "generator",
        "pvsystem",
        "storage",
        "invcontrol",
    }
    _dropped_counts: dict[str, int] = {}
    _dropped_names: dict[str, list] = {}
    for elt_name in dss.Circuit.AllElementNames():
        cls, _, name = elt_name.partition(".")
        cls = cls.lower()
        if cls not in _handled_dss_classes:
            _dropped_counts[cls] = _dropped_counts.get(cls, 0) + 1
            _dropped_names.setdefault(cls, []).append(name.lower())
    warn_dropped_elements(
        _logger, "OpenDSS", _dropped_counts, report=report, ids=_dropped_names
    )

    description = f"Imported from OpenDSS circuit (f0={f0_hz} Hz). " + (
        "Single-phase positive-sequence equivalent."
        if phase_mode is PhaseMode.SINGLE_PHASE_EQUIV
        else "Three-phase (abc) with real DSS phases, n×n line matrices, and load connections."
    )
    grid = Grid(
        types=line_types.library(),
        base_frequency_hz=f0_hz,
        nodes=nodes,
        branches=branches,
        appliances=appliances,
        metadata=make_metadata(
            name="opendss_import", description=description, phase_mode=phase_mode
        ),
    )
    resolve_converted_line_models(
        grid, _logger, tool="OpenDSS", requested=harmonic_line_model
    )
    _apply_line_earth_return(grid, line_earth, f0_hz, earth_return, report)
    _record_centre_tapped(
        grid, id_map["centre_tapped"], centre_tapped, asymmetric_halves, report
    )
    finalize_report(report, grid, _logger)
    if return_report:
        return grid, id_map, report
    return grid, id_map


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _centre_tapped_transformer(
    unit: CentreTappedUnit,
    trafo_id: int,
    name: str,
    bus_name_to_node_id: dict[str, int],
    phase_mode: PhaseMode,
    two_pi_f0: float,
) -> Transformer:
    """Schema transformer of a split-phase unit (see ``to_grid`` ``centre_tapped``)."""
    s_hv = unit.s_rated_va
    g_m = unit.noload_loss_pct / 100.0 * s_hv / unit.u_rated_from_v**2
    l_m: Optional[float] = None
    if unit.imag_pct > 0.0:
        b_m = unit.imag_pct / 100.0 * s_hv / unit.u_rated_from_v**2
        l_m = 1.0 / (two_pi_f0 * b_m)
    common: dict[str, Any] = dict(
        id=trafo_id,
        name=name,
        from_node=bus_name_to_node_id[unit.primary_bus],
        to_node=bus_name_to_node_id[unit.secondary_bus],
        series_resistance_ohm=unit.series_resistance_ohm,
        series_inductance_h=unit.series_reactance_ohm / two_pi_f0,
        magnetizing_conductance_s=g_m,
        magnetizing_inductance_h=l_m,
        harmonic_xr_constant=unit.xr_constant,
        provenance=_PROVENANCE,
    )
    if phase_mode is PhaseMode.SINGLE_PHASE_EQUIV:
        return Transformer(
            **common,
            from_phases=phases_for(phase_mode),
            to_phases=phases_for(phase_mode),
            s_rated_va=equivalent_power(phase_mode, s_hv),
            u_rated_from_v=equivalent_voltage(phase_mode, unit.u_rated_from_v),
            u_rated_to_v=equivalent_voltage(phase_mode, unit.u_rated_to_v),
            from_connection=WindingConnection.WYE_GROUNDED,
            to_connection=WindingConnection.WYE_GROUNDED,
            tap=ComplexTap(ratio_magnitude=unit.ratio, shift_deg=0.0),
        )
    neutral = (Phase.N,) if unit.centre == 4 else ()
    return Transformer(
        **common,
        from_phases=unit.primary_phases,
        to_phases=(unit.x1, unit.x2) + neutral,
        s_rated_va=s_hv,
        u_rated_from_v=unit.u_rated_from_v,
        u_rated_to_v=unit.u_rated_to_v,
        from_connection=(
            WindingConnection.DELTA
            if unit.primary_delta
            else WindingConnection.WYE_GROUNDED
        ),
        to_connection=WindingConnection.WYE_GROUNDED,
        tap=ComplexTap(ratio_magnitude=unit.ratio, shift_deg=0.0),
        centre_tap=CentreTap(
            half_resistance_ohm=unit.half_resistance_ohm,
            half_inductance_h=unit.half_reactance_ohm / two_pi_f0,
        ),
    )


def _record_centre_tapped(
    grid: Grid,
    names: dict[str, int],
    option: str,
    asymmetric: list[str],
    report: ConversionReport,
) -> None:
    """Stamp the count on the grid and report the converted split-phase units."""
    if not names:
        return
    grid.metadata.tags["centre_tapped_units"] = str(len(names))
    grid.metadata.tags["centre_tapped_mode"] = option
    if option == "two_winding":
        message = (
            f"{len(names)} split-phase (centre-tapped, three-winding) transformer(s) "
            "replaced by a two-winding single-phase transformer of the same kVA, "
            "with the secondary as one winding at the full voltage and the legs "
            "merged into one node; the leg imbalance and centre-tap current are "
            "not represented."
        )
        report.approximated(
            "opendss.centre_tapped_two_winding",
            message,
            element_type="transformer",
            ids=list(names),
            affects=("fundamental", "unbalanced", "harmonic"),
            announced=True,
        )
    else:
        message = (
            f"{len(names)} split-phase transformer(s) converted to a centre-tapped "
            "transformer."
        )
    if asymmetric:
        report.approximated(
            "opendss.centre_tapped_halves",
            f"{len(asymmetric)} split-phase transformer(s) have half windings of "
            "different leakage (XHL != XHT); the centre-tap model has two equal "
            "halves, so each takes the mean. The primary-to-full-secondary impedance "
            "is exact; the voltage difference between unequally loaded legs is not.",
            element_type="transformer",
            ids=asymmetric,
            affects=("unbalanced", "harmonic"),
        )
    _logger.warning("OpenDSS: %s Names: %s", message, ", ".join(list(names)[:20]))


def _xy_curve(dss: Any, name: str) -> Characteristic:
    """An OpenDSS ``XYcurve`` as a pgml characteristic (linear, held outside)."""
    dss.XYCurves.Name(name)
    if dss.XYCurves.Name().lower() != name.lower():
        raise ConversionError(f"OpenDSS XYcurve '{name}' not found")
    return Characteristic(
        x_values=[float(v) for v in dss.XYCurves.XArray()],
        y_values=[float(v) for v in dss.XYCurves.YArray()],
    )


def _import_inv_controls(
    dss: Any,
    id_map: dict,
    nodes: list,
    appliances: list,
    report,
    phase_mode: PhaseMode,
) -> None:
    """Attach each ``InvControl`` as an inverter control law on its DER.

    Mapped exactly: ``mode=VOLTVAR`` (``vvc_curve1`` as ``VoltVarControl``,
    ``RefReactivePower`` VARMAX -> ``QReference.RATED`` with the inverter kVA as the
    base, VARAVAIL -> ``QReference.AVAILABLE``), ``mode=VOLTWATT`` (``voltwatt_curve``
    as ``VoltWattControl``) and ``CombiMode=VV_VW`` (both curves). The controlled
    element's kVA rating becomes ``s_rated_va`` undivided: both rate the whole
    element, whatever its phase count. ``voltage_curvex_ref`` must be
    ``rated``: OpenDSS then measures the per-unit voltage against the element's own
    ``kv``, and the converter checks that it equals the host node's rated voltage,
    the base of pgml's characteristics. A Volt-Watt curve on the ``PMPPPU`` axis is
    a fraction of Pmpp, pgml's a fraction of the available power, so the
    controlled element's active power is reset to ``Pmpp * irradiance`` and the
    two agree at irradiance 1 (any other value is reported). Everything else
    (other modes, monitored buses, averaging windows, a DER the converter did not
    import) is reported as dropped, with the reason.
    """
    dss.Circuit.SetActiveClass("InvControl")
    if dss.ActiveClass.Count() == 0:
        return
    by_id = {a.id: a for a in appliances}
    node_by_id = {n.id: n for n in nodes}
    der_ids = {}
    for kind in ("pvsystem", "generator", "storage"):
        for name, ident in id_map[kind].items():
            der_ids[f"{kind}.{name}"] = ident
    dropped: dict[str, str] = {}
    mapped: list[str] = []
    approximations: list[str] = []
    ret = dss.ActiveClass.First()
    while ret:
        name = dss.ActiveClass.Name().lower()
        prop = lambda key: str(dss.Properties.Value(key)).strip()  # noqa: E731
        mode = prop("Mode").upper()
        combi = prop("CombiMode").upper()
        curve_ref = prop("Voltage_CurveX_Ref").upper()
        q_ref = prop("RefReactivePower").upper()
        vw_axis = prop("VoltWattYAxis").upper()
        der_list = [
            t.strip().strip("[]").lower()
            for t in prop("DERList").strip("[]").replace(",", " ").split()
        ]
        try:
            if combi and combi != "NONE":
                if combi != "VV_VW":
                    raise ConversionError(f"CombiMode={combi} is not mapped")
                law = "vv_vw"
            elif mode == "VOLTVAR":
                law = "vv"
            elif mode == "VOLTWATT":
                law = "vw"
            else:
                raise ConversionError(f"mode={mode or 'none'} is not mapped")
            if law in ("vv", "vv_vw") and curve_ref != "RATED":
                raise ConversionError(
                    f"voltage_curvex_ref={curve_ref} is not mapped (only rated)"
                )
            if law in ("vv", "vv_vw") and q_ref not in ("VARMAX", "VARAVAL"):
                raise ConversionError(f"RefReactivePower={q_ref} is not mapped")
            if law in ("vw", "vv_vw") and vw_axis not in ("PMPPPU", "PAVAILABLEPU"):
                raise ConversionError(f"VoltWattYAxis={vw_axis} is not mapped")
            if not der_list:
                raise ConversionError("DERList is empty")
            targets = []
            for entry in der_list:
                ident = der_ids.get(entry)
                if ident is None:
                    raise ConversionError(f"controlled element {entry} not imported")
                targets.append((entry, by_id[ident]))
            for entry, der in targets:
                if getattr(der, "voltage_regulation", None) is not None:
                    raise ConversionError(
                        f"{entry} is a voltage-regulating generator (model=3)"
                    )
                if getattr(der, "control", None) is not None:
                    raise ConversionError(f"{entry} already carries a control law")
            # reading a curve changes the active element, so read the names first
            vv_name, vw_name = prop("VVC_Curve1"), prop("VoltWatt_Curve")
            vv = _xy_curve(dss, vv_name) if law != "vw" else None
            vw = _xy_curve(dss, vw_name) if law != "vv" else None
            q_reference = "available" if q_ref == "VARAVAL" else "rated"
            for entry, der in targets:
                cls, _, elt = entry.partition(".")
                dss.Circuit.SetActiveElement(entry)
                kv = float(dss.Properties.Value("kv")) * 1e3
                kva = float(dss.Properties.Value("kva")) * 1e3
                node = node_by_id[der.node]
                kv_node = equivalent_voltage(phase_mode, kv)
                node_rated_v = _nameplate_voltage(
                    node, delta=der.connection == WindingConnection.DELTA
                )
                if abs(kv_node - node_rated_v) > 1e-6 * node_rated_v:
                    raise ConversionError(
                        f"{entry}: element kv {kv:g} V differs from the node rated "
                        f"voltage {node_rated_v:g} V, so the curve voltage "
                        "base is not the node base"
                    )
                if law != "vw" and q_ref == "VARMAX":
                    kvar_max = float(dss.Properties.Value("kvarMax")) * 1e3
                    if abs(kvar_max - kva) > 1e-6 * kva:
                        raise ConversionError(
                            f"{entry}: kvarMax {kvar_max:g} var differs from the kVA "
                            f"rating {kva:g} VA, which pgml uses as the Q base"
                        )
                s_rated = equivalent_power(phase_mode, kva)
                if law == "vv":
                    der.control = VoltVarControl(
                        characteristic=vv, s_rated_va=s_rated, q_reference=q_reference
                    )
                elif law == "vw":
                    der.control = VoltWattControl(characteristic=vw, s_rated_va=s_rated)
                else:
                    der.control = VoltVarVoltWattControl(
                        volt_var=vv,
                        volt_watt=vw,
                        s_rated_va=s_rated,
                        q_reference=q_reference,
                    )
                if law != "vv" and cls == "pvsystem":
                    dss.PVsystems.Name(elt)
                    pmpp = float(dss.PVsystems.Pmpp()) * 1e3
                    irradiance = float(dss.PVsystems.Irradiance())
                    pct = float(dss.Properties.Value("%Pmpp")) / 100.0
                    available = pmpp * irradiance * pct
                    der.p_nom_w = equivalent_power(phase_mode, available)
                    if vw_axis == "PMPPPU" and abs(irradiance * pct - 1.0) > 1e-9:
                        approximations.append(entry)
            mapped.append(name)
        except ConversionError as exc:
            dropped[name] = str(exc)
        dss.Circuit.SetActiveClass("InvControl")
        ret = dss.ActiveClass.Next()
    if mapped:
        _logger.info(
            "OpenDSS -> Grid: %d InvControl element(s) mapped to inverter control "
            "laws: %s.",
            len(mapped),
            ", ".join(mapped),
        )
    if approximations:
        report.approximated(
            "invcontrol.voltwatt_pmpp_axis",
            "Volt-Watt curves on the PMPPPU axis limit a fraction of Pmpp, pgml a "
            "fraction of the available power (Pmpp * irradiance * %Pmpp); with the "
            "irradiance away from 1 the curtailment differs by that factor.",
            element_type="pvsystem",
            ids=approximations,
            affects=("fundamental", "unbalanced"),
        )
    if dropped:
        for name, reason in dropped.items():
            _logger.warning(
                "OpenDSS InvControl '%s' is NOT converted (%s); the controlled "
                "elements keep their present solved P/Q without a control law.",
                name,
                reason,
            )
        report.dropped(
            "invcontrol",
            "These InvControl elements are not mapped (see values for the reason "
            "per element); their DER keep the solved P/Q snapshot without a "
            "control law.",
            ids=list(dropped),
            affects=("fundamental", "unbalanced"),
            values=dropped,
            announced=True,
        )


def _apply_line_earth_return(
    grid: Grid,
    line_earth: dict[int, tuple[float, float, float]],
    f0_hz: float,
    earth_return: str,
    report,
) -> None:
    """Carry each line's ``Rg``/``Xg``/``rho`` into the grid or into the report.

    OpenDSS corrects a lumped line at order ``h`` as ``R += Rg*(h-1)`` and
    ``X = h*(X - 0.5*KXg*ln h)`` on every matrix entry, ``KXg = Xg /
    ln(658.5*sqrt(rho/f0))``. Added to every entry, the term is a pure zero-sequence
    one, ``R0 += 3*Rg*(h-1)`` and ``X0 = h*(X0 - 1.5*KXg*ln h)``, which is pgml's
    sequence-aware earth-return law with ``resistance_coeff = Rg/f0`` and
    ``reactance_coeff = KXg/f0`` per metre. Only a line resolved to the
    ``sequence_aware`` model has a zero sequence to carry it; the other line models
    are reported instead.
    """
    from pgml import defaults as _d

    from pgml.convert._report import ModelMatch

    lines = {ln.id: ln for ln in grid.branches if ln.id in line_earth}
    if not lines:
        return
    rc_default = float(_d.get("line.earth_return.resistance_coeff_ohm_per_m_per_hz"))
    kx_default = float(_d.get("line.earth_return.reactance_coeff_ohm_per_m_per_hz"))
    written: list[int] = []
    other_model: list[int] = []
    values_rg: list[float] = []
    values_xg: list[float] = []
    values_rho: list[float] = []
    for line_id, ln in lines.items():
        rg_m, xg_m, rho = line_earth[line_id]
        values_rg.append(rg_m)
        values_xg.append(xg_m)
        values_rho.append(rho)
        if getattr(ln, "harmonic_line_model", None) != "sequence_aware":
            other_model.append(line_id)
            continue
        if earth_return != "opendss":
            continue
        log_term = math.log(658.5 * math.sqrt(rho / f0_hz))
        ln.earth_return = EarthReturnModel(
            resistance_coeff_ohm_per_m_per_hz=rg_m / f0_hz,
            reactance_coeff_ohm_per_m_per_hz=xg_m / (f0_hz * log_term),
            x0_frequency="carson_sublinear" if xg_m > 0.0 else "linear",
            x0_nonnegative=False,
            r0_includes_earth_return=True,
        )
        # OpenDSS applies no conductor skin effect; reproducing its law means the
        # line must not resolve the modeling default at assembly time.
        ln.harmonic_skin_effect = False
        written.append(line_id)
    values = {
        "rg_ohm_per_m_min": min(values_rg),
        "rg_ohm_per_m_max": max(values_rg),
        "xg_ohm_per_m_min": min(values_xg),
        "xg_ohm_per_m_max": max(values_xg),
        "rho_ohm_m_min": min(values_rho),
        "rho_ohm_m_max": max(values_rho),
        "pgml_rg_ohm_per_m": rc_default * f0_hz,
        "pgml_kxg_ohm_per_m": kx_default * f0_hz,
        "base_frequency_hz": f0_hz,
    }
    seq_ids = [i for i in lines if i not in other_model]
    if seq_ids:
        if written:
            message = (
                "Each line's OpenDSS Rg/Xg/rho was written into its earth_return, so "
                "pgml applies OpenDSS's own earth-return law and coefficients to "
                "these lines."
            )
        else:
            message = (
                "OpenDSS applies each line's Rg/Xg/rho earth-return correction at "
                "harmonic orders; pgml uses the physical metric Carson coefficients "
                "from line.earth_return.* instead (see values). OpenDSS's default "
                "Rg/Xg are 60 Hz values per 1000 ft reinterpreted in the line's "
                "units."
            )
        report.model_difference(
            "line.earth_return_parameters",
            message,
            element_type="line",
            ids=seq_ids,
            affects=("harmonic",),
            source_model="per-line Rg, Xg, rho at the line's base frequency",
            pgml_model="line.earth_return.* coefficients unless earth_return='opendss'",
            match=ModelMatch(
                arguments={"to_grid.earth_return": "opendss"},
                reference="Rg=0 Xg=0 on the OpenDSS lines removes the term there",
            ),
            matched=bool(written),
            values=values,
        )
        if written:
            _logger.info(
                "OpenDSS -> Grid: earth-return Rg/Xg/rho of %d line(s) written into "
                "Line.earth_return (OpenDSS's own frequency law).",
                len(written),
            )
    if other_model:
        report.model_difference(
            "line.earth_return_unrepresented",
            "OpenDSS applies its Rg/Xg earth-return correction to these lines at "
            "harmonic orders, but their pgml line model carries no zero-sequence "
            "earth term (a single-phase equivalent or a positive-sequence / naive "
            "model), so the correction is absent in pgml.",
            element_type="line",
            ids=other_model,
            affects=("harmonic",),
            source_model="Rg/Xg correction on every matrix entry",
            pgml_model="no earth-return term on this line model",
            match=ModelMatch(
                arguments={
                    "to_grid.phase_mode": "THREE_PHASE",
                    "to_grid.harmonic_line_model": "sequence_aware",
                    "to_grid.earth_return": "opendss",
                },
                reference="Rg=0 Xg=0 on the OpenDSS lines removes the term there",
            ),
            values=values,
        )


def _phase_num_to_enum(phase_num: int) -> Phase:
    """Map an OpenDSS bus-node index (1, 2, 3, 4) to our Phase enum (A, B, C, N).

    OpenDSS numbers bus conductors 1=A, 2=B, 3=C; index 4 on a four-wire bus
    (``bus1=Bus.1.2.3.4``) is the explicit neutral conductor. Index 0 is the
    grounded reference node — it never appears in ``YNodeOrder`` and must be
    dropped from connection strings by the caller, not mapped to a phase row.
    Any other index has no phase-domain equivalent and raises.
    """
    _MAP: dict[int, Phase] = {1: Phase.A, 2: Phase.B, 3: Phase.C, 4: Phase.N}
    try:
        return _MAP[phase_num]
    except KeyError:
        raise ConversionError(
            f"OpenDSS bus-node index {phase_num} has no phase-domain mapping "
            "(expected 1=A, 2=B, 3=C, 4=N; 0 is the grounded reference)."
        ) from None


def _parse_bus_connection(bus_str: str, n_phases: int) -> tuple[str, list[Phase]]:
    """Parse a DSS bus connection string ``'busname.1.2.3'`` into ``(bus_name, [phases])``.

    Node index ``0`` (a conductor tied to the grounded reference, e.g. the
    return conductor of ``"bus0.1.0"``) is dropped: the ground return is
    implicit in the grid model's grounded-wye convention and has no node-phase
    row.

    Parameters
    ----------
    bus_str:
        Lowercase DSS bus string, e.g. ``"bus0.1"`` or ``"bus0.1.2.3"``.
    n_phases:
        Number of phases for the element (used to default phases if not explicit).

    Returns
    -------
    (bus_name, [Phase, ...])
        ``bus_name``: lowercase bus name (without phase suffixes).
        ``phases``: ordered list of Phase enum values.
    """
    parts = bus_str.split(".")
    bus_name = parts[0]
    if len(parts) > 1:
        phase_nums = [int(p) for p in parts[1:] if p.isdigit()]
        phases = [_phase_num_to_enum(pn) for pn in phase_nums if pn != 0]
    else:
        # Default: phases 1..n_phases
        phases = [_phase_num_to_enum(i + 1) for i in range(n_phases)]
    return bus_name, phases


def _cyclic_rotation_steps(phase_nums: list[int], n_phases: int, bus_str: str) -> int:
    """Classify a winding's phase-conductor order as identity or a cyclic rotation.

    Returns ``r`` such that ``phase_nums[k] == ((k + r) % n_phases) + 1`` for
    every ``k`` -- e.g. ``[2, 3, 1]`` is ``r=1`` (the conductor order is
    (A, B, C) rotated one step: winding terminal 1 lands on the bus's phase
    B conductor, terminal 2 on C, terminal 3 on A).

    Only a genuine cyclic rotation of a 3-phase winding is realisable as a
    constant vector-group clock shift -- each step contributes exactly +-4
    clock steps (+-120 deg), verified against a live OpenDSS solve (see the
    "Cyclic winding-bus rotation" paragraph of the modelling conventions page) and matching
    :mod:`pgml.assembly._transformer`'s own internal cyclic-permutation clock
    mechanism (``_cyclic_power``). Any OTHER permutation (e.g. swapping two
    conductors) reverses the phase-rotation sequence (A->C->B->A instead of
    A->B->C->A), which is a genuinely different physical winding and cannot
    be expressed by any bus-conductor rotation -- it raises rather than
    silently producing a wrong clock. Non-3-phase windings must use the
    identity order; the rotation concept is specific to the 3-phase A/B/C
    cyclic group.
    """
    if n_phases != 3:
        if phase_nums != list(range(1, n_phases + 1)):
            raise ConversionError(
                f"transformer winding bus {bus_str!r}: a non-identity phase "
                f"conductor order is only supported for 3-phase windings "
                f"(got {n_phases} phases)."
            )
        return 0
    for r in range(3):
        if all(phase_nums[k] == ((k + r) % 3) + 1 for k in range(3)):
            return r
    raise ConversionError(
        f"transformer winding bus {bus_str!r}: phase conductor order "
        f"{phase_nums} is neither the identity nor a cyclic rotation of "
        "(1, 2, 3) -- a non-cyclic permutation reverses the phase-rotation "
        "sequence and cannot be expressed as a constant vector-group clock "
        "shift; not supported."
    )


def _parse_transformer_winding_bus(
    bus_str: str, n_phases: int
) -> tuple[str, list[Phase], bool, int]:
    """Parse a transformer winding bus string into ``(bus_name, phases, grounded, rotation)``.

    ``phases`` is ALWAYS the canonical ``(Phase.A, Phase.B, ...)`` order for
    ``n_phases`` conductors -- never the raw DSS conductor-index order --
    because the phase-domain transformer stamp
    (:func:`pgml.assembly._transformer.block_incidence`) assumes winding
    position ``k`` IS bus phase ``k``. Any physical rotation of the bus
    connection (e.g. ``bus=lv.2.3.1.0``) is reported separately via
    ``rotation`` so the caller folds it into the vector-group clock instead
    of baking it into the row order (see :func:`_cyclic_rotation_steps`).

    ``grounded`` applies only to a WYE winding (a DELTA winding has no neutral
    and the caller ignores it): ``True`` when the winding's neutral is
    solidly tied to the system ground reference node ``0`` -- either
    implicitly, via OpenDSS's shorthand-bus rule (a bus string with no
    explicit ``(n_phases+1)``-th conductor auto-grounds the missing neutral),
    or explicitly via a trailing ``.0``. An explicit NON-ZERO
    ``(n_phases+1)``-th conductor (e.g. ``.4``) creates a genuine
    floating/impedance-grounded neutral node (governed by the winding's
    ``Rneut``/``Xneut``), which this converter does not model (the caller
    raises :class:`~pgml.errors.ConversionError`).

    Parameters
    ----------
    bus_str:
        Lowercase DSS bus string for one transformer terminal, e.g.
        ``"hv.1.2.3"``, ``"lv.1.2.3.0"``, or the rotated ``"lv.2.3.1.0"``.
    n_phases:
        Number of phase conductors on the transformer (``CktElement.NumPhases()``).
    """
    parts = bus_str.split(".")
    bus_name = parts[0]
    node_nums = [int(p) for p in parts[1:] if p.isdigit()]
    if not node_nums:
        node_nums = list(range(1, n_phases + 1))
    phase_nums = node_nums[:n_phases]
    if len(phase_nums) != n_phases:
        raise ConversionError(
            f"transformer winding bus {bus_str!r}: expected {n_phases} phase "
            f"conductors, found {len(phase_nums)}."
        )
    rotation = _cyclic_rotation_steps(phase_nums, n_phases, bus_str)
    phases = [_phase_num_to_enum(i + 1) for i in range(n_phases)]
    grounded = len(node_nums) <= n_phases or node_nums[n_phases] == 0
    return bus_name, phases, grounded, rotation


def _flat_to_matrix(flat: list[float], n: int) -> list[list[float]]:
    """Reshape a flat list of n*n values (row-major) into an n x n list-of-lists."""
    return [[flat[i * n + j] for j in range(n)] for i in range(n)]


def _positive_sequence_scalar(mat_per_m_flat: list[float], n: int) -> float:
    """Reduce a flat n x n per-length matrix to its positive-sequence scalar.

    For a genuinely single-conductor line (``n == 1``) this is exactly the
    ``[0][0]`` entry. For a coupled multi-phase line, the positive-sequence
    quantity is ``Z1 = Z_self - Z_mutual`` (mean diagonal minus mean
    off-diagonal) -- using the self entry alone ignores the mutual coupling
    and overstates the positive-sequence impedance. The identical
    reduction applied to the Maxwell C matrix gives ``C1 = C_self - C_mutual``;
    C's off-diagonal entries are NEGATIVE (mutual coupling reduces net
    charge), so subtracting them INCREASES C1 above C_self, which is the
    physically correct direction (more shunt charging capacity in the
    positive-sequence than any single conductor sees on its own).
    """
    if n == 1:
        return mat_per_m_flat[0]
    mat = _flat_to_matrix(mat_per_m_flat, n)
    diag_mean = sum(mat[i][i] for i in range(n)) / n
    off_vals = [mat[i][j] for i in range(n) for j in range(n) if i != j]
    off_mean = sum(off_vals) / len(off_vals)
    return diag_mean - off_mean


def _parse_dss_float_array(text: str) -> list[float]:
    """Parse an OpenDSS ``? Class.name.Property`` array-valued query result.

    OpenDSS renders an array-valued property as e.g. ``"[ 1.2 3.4 5.6]"``
    (whitespace-separated, no reliable comma delimiter) -- this strips the
    brackets and splits on any whitespace/comma.
    """
    cleaned = text.strip().strip("[]").replace(",", " ")
    return [float(tok) for tok in cleaned.split()]


def _dss_query(dss: Any, class_name: str, elem_name: str, prop: str) -> str:
    """Read a single DSS element property via the ``? Class.name.Property`` text API.

    Used for properties not exposed by a dedicated ``opendssdirect`` accessor
    (e.g. ``PVSystem``/``Storage`` connection and rating properties).
    """
    dss.Text.Command(f"? {class_name}.{elem_name}.{prop}")
    return dss.Text.Result().strip()


def _der_harmonic_model(
    dss: Any,
    class_name: str,
    name: str,
    n_phases: int,
    connection: WindingConnection,
    phase_mode: PhaseMode,
    f0_hz: float,
    *,
    one_leg: bool = False,
) -> tuple[HarmonicImpedance, Optional[StaticSpectrum]]:
    """Read the native passive impedance and internal-voltage spectrum.

    Machine harmonics use pure Xdpp; XRdp belongs to the dynamic model. PV and
    storage use %R/%X on the device's own kV/kVA base. OpenDSS scales the imaginary
    part of the resulting *admittance*, which differs from series R/L when R>0.
    A one-phase element across two phase conductors (``one_leg``) raises: pgml's
    ``opendss_voltage`` reference is not defined on a two-phase delta device.
    """
    if one_leg:
        raise ConversionError(
            f"{class_name}.{name}: native harmonic import does not support a "
            "one-phase element across two phase conductors (a phase-to-phase "
            "element); use der_harmonics=False for fundamental-only import"
        )
    native_conn = _dss_query(dss, class_name, name, "conn").lower()
    if n_phases not in (1, 3) or (n_phases == 1 and native_conn == "delta"):
        raise ConversionError(
            f"{class_name}.{name}: native harmonic import supports one-phase WYE "
            "and three-phase WYE/DELTA; use der_harmonics=False for fundamental-only import"
        )
    kv = float(_dss_query(dss, class_name, name, "kV"))
    kva = float(_dss_query(dss, class_name, name, "kVA"))
    if kv <= 0 or kva <= 0:
        raise ConversionError(f"{class_name}.{name} requires positive kV and kVA")
    base_frequency = float(_dss_query(dss, class_name, name, "BaseFreq"))
    if not math.isclose(base_frequency, f0_hz, rel_tol=1e-10):
        raise ConversionError(
            f"{class_name}.{name} BaseFreq differs from the fundamental solution; "
            "convert from a solved fundamental snapshot at the device base frequency"
        )
    z_base = kv * kv * 1000.0 / kva
    if class_name == "Generator":
        r = 0.0
        x = float(_dss_query(dss, class_name, name, "Xdpp")) * z_base
    else:
        r = float(_dss_query(dss, class_name, name, "%R")) * z_base / 100.0
        x = float(_dss_query(dss, class_name, name, "%X")) * z_base / 100.0
    # Native harmonic Yprim divides the star admittance by three for delta.
    # The balanced positive-sequence reduction retains its star-equivalent value.
    factor = (
        3.0
        if connection == WindingConnection.DELTA and phase_mode is PhaseMode.THREE_PHASE
        else 1.0
    )
    impedance = HarmonicImpedance(
        resistance_ohm=r * factor,
        inductance_h=x * factor / (2.0 * math.pi * f0_hz),
        frequency_model="opendss_admittance",
        spectrum_reference="opendss_voltage",
    )
    spec_name = _dss_query(dss, class_name, name, "spectrum").strip("\"'")
    spectrum = None
    try:
        if spec_name and spec_name.lower() != "none":
            orders = _parse_dss_float_array(
                _dss_query(dss, "Spectrum", spec_name, "harmonic")
            )
            magnitudes = _parse_dss_float_array(
                _dss_query(dss, "Spectrum", spec_name, "%mag")
            )
            angles = _parse_dss_float_array(
                _dss_query(dss, "Spectrum", spec_name, "angle")
            )
            if len(orders) != len(magnitudes) or len(orders) != len(angles):
                raise ConversionError(f"Spectrum.{spec_name} has inconsistent arrays")
            if any(h < 1 or not float(h).is_integer() for h in orders):
                raise ConversionError(
                    f"Spectrum.{spec_name} includes unsupported interharmonics"
                )
            # Spectrum.GetMult removes h times the fundamental phase angle and
            # uses %mag/100 directly. pgml's stored order1 is a normalization anchor.
            angle1 = next((a for h, a in zip(orders, angles) if h == 1), 0.0)
            components = [HarmonicComponent(order=1, magnitude_pu=1.0, phase_deg=0.0)]
            components.extend(
                HarmonicComponent(
                    order=int(h), magnitude_pu=m / 100.0, phase_deg=a - h * angle1
                )
                for h, m, a in zip(orders, magnitudes, angles)
                if h != 1
            )
            spectrum = StaticSpectrum(spectrum=SpectrumPoint(components=components))
    finally:
        dss.Circuit.SetActiveElement(f"{class_name}.{name}")
    return impedance, spectrum


def _nameplate_voltage(node: Any, *, delta: bool = False) -> float:
    """The voltage [V] an element's ``kV`` is compared with, from the node's ratings.

    Built from :func:`pgml.assembly.node_voltage_magnitude`, so a node that sets
    ``u_rated_ln_v`` is read correctly. A delta element sees the phase-to-phase rating.
    Any other element sees the node nameplate as the reader stores it: line-to-line on
    a node with three or more phase rows, line-to-neutral on a node with fewer.
    """
    if delta:
        return float(node_voltage_magnitude(node, line_to_line=True, plain=True))
    line_to_neutral = float(node_voltage_magnitude(node, plain=True))
    return line_to_neutral * _SQRT3 if len(node.phases) >= 3 else line_to_neutral


def _one_leg_phases(
    dss: Any, n_phases: int, phase_mode: PhaseMode
) -> Optional[tuple[Phase, Phase]]:
    """The two phases of a one-phase element placed across two phase conductors.

    A one-phase OpenDSS element has two conductors: for ``conn=delta`` the two ends
    of its single phase-to-phase leg, for ``conn=wye`` the phase and its return
    terminal (``NodeOrder()`` of a ``Load``, ``Generator``, ``PVSystem``, ``Storage``
    or of a single-terminal delta ``Capacitor``/``Reactor``). When the second
    conductor is itself a phase (``bus.1.2``) the element sits between the two phases
    in either connection: a pgml two-phase DELTA appliance, ordered as OpenDSS orders
    it. A neutral or ground return (``bus.1``, ``bus.1.0``, ``bus.1.4``) is not a leg
    and returns ``None``, as does anything outside :data:`PhaseMode.THREE_PHASE`
    (the single-phase equivalent has one phase row). The active ``CktElement`` must
    be the element in question.
    """
    if n_phases != 1 or phase_mode is not PhaseMode.THREE_PHASE:
        return None
    node_order = [int(n) for n in dss.CktElement.NodeOrder()]
    if len(node_order) != 2:
        return None
    first, second = node_order
    if first == second or not (1 <= first <= 3 and 1 <= second <= 3):
        return None
    return _phase_num_to_enum(first), _phase_num_to_enum(second)


def _rate_node_phase_to_phase(node: Any) -> None:
    """Give a node with fewer than three phase rows the rating a delta element needs.

    The reader stores such a node line-to-neutral (``u_rated_v = U_LL/sqrt(3)``). A
    delta appliance is rated at ``u_rated_v`` taken as phase-to-phase, which on that
    node needs ``u_rated_ln_v`` (:func:`pgml.assembly.node_voltage_magnitude`): the
    stored value becomes ``u_rated_ln_v`` and ``u_rated_v`` the phase-to-phase
    voltage, so every wye element and per-unit base on the node is unchanged.
    """
    if len(node.phases) >= 3 or node.u_rated_ln_v is not None:
        return
    line_to_neutral = float(node.u_rated_v)
    node.u_rated_v = line_to_neutral * _SQRT3
    node.u_rated_ln_v = line_to_neutral


def _warn_one_leg_voltage_base(
    dss: Any, kind: str, name: str, node: Any, report: ConversionReport
) -> None:
    """Report a one-leg element whose ``kV`` is not the node's phase-to-phase voltage.

    A constant-impedance, constant-current or ZIP element is referred to its own
    ``kV`` by OpenDSS and to the node's phase-to-phase rating by pgml, so a different
    ``kV`` changes the element's admittance (by the squared ratio) and current.
    Nominal P/Q are not rescaled.
    """
    kv_v = float(dss.Properties.Value("kV")) * 1_000.0
    node_v = float(node_voltage_magnitude(node, line_to_line=True, plain=True))
    if abs(kv_v - node_v) <= 1e-3 * node_v:
        return
    _logger.warning(
        "OpenDSS %s '%s' spans two phases with kV=%g V, but the node is rated %g V "
        "phase-to-phase; its voltage-dependent law is referred to the node rating, "
        "so a constant-impedance/-current/ZIP element differs from OpenDSS by "
        "the ratio of the two.",
        kind,
        name,
        kv_v,
        node_v,
    )
    report.approximated(
        "load.one_leg_voltage_base",
        "A voltage-dependent load across two phases is referred to its own kV by "
        "OpenDSS and to the node's phase-to-phase rating by pgml; the two differ for "
        "this element. Nominal P/Q are not rescaled.",
        element_type="load",
        ids=[name],
        affects=("fundamental", "unbalanced", "harmonic"),
        values={"element_kv_v": kv_v, "node_rating_v": node_v},
        announced=True,
    )


def _refuse_open_delta(
    dss: Any, kind: str, name: str, n_phases: int, is_delta: bool
) -> None:
    """Raise :class:`~pgml.errors.ConversionError` for an OpenDSS open delta.

    OpenDSS gives a delta element of two phases three conductors and stamps one
    phase-to-phase leg per phase, between conductors 1-2 and 2-3 (the "open delta" of
    ``SetNcondsForConnection`` in ``Load``, ``Generator``, ``PVSystem``, ``Storage``,
    ``Capacitor`` and ``Reactor``). The third conductor is whatever the bus string
    assigns, node 0 (ground) when it names only two nodes. A pgml DELTA appliance on
    two phases is ONE phase-to-phase element, so no single appliance represents the
    two legs. The active ``CktElement`` must be the element in question.
    """
    if not (is_delta and n_phases == 2):
        return
    bus = dss.CktElement.BusNames()[0].split(".")[0].lower()
    nodes = ".".join(str(int(n)) for n in dss.CktElement.NodeOrder())
    raise ConversionError(
        f"OpenDSS {kind} '{name}' is an open delta (phases=2 conn=delta, legs "
        f"between conductors 1-2 and 2-3 on {bus}.{nodes}). pgml has no "
        "single-element model of an open delta: a two-phase delta appliance is one "
        "phase-to-phase element. Split it into two two-phase delta elements, one "
        "per leg, in the source model."
    )


def _parse_appliance_bus_connection(
    dss: Any, n_phases: int
) -> tuple[str, list[Phase], Optional[Phase]]:
    """Resolve a single-terminal PC element's (Load/Generator/Storage/PVSystem)
    bus connection using ``CktElement.NodeOrder()`` -- OpenDSS's OWN resolved
    conductor/return assignment (including its bus-string default-padding
    rules) -- rather than re-parsing the bus string.

    The active ``CktElement`` must already be the element in question.
    ``Phases=`` (``NumPhases()``) is the number of PHASE conductors; OpenDSS
    silently appends exactly ONE extra return conductor beyond that count for
    a (default) WYE connection -- defaulting to the grounded reference node 0
    when not given explicitly, or the caller's own explicit
    ``(n_phases+1)``-th bus-string suffix (typically ``4``, an explicit
    neutral tie) otherwise. A DELTA connection has NO such extra conductor
    (phase-to-phase only; ``NodeOrder()`` is exactly ``n_phases`` long).

    Returns ``(bus_name, phases, explicit_return)``: ``phases`` are the
    ``n_phases`` phase-conductor rows (canonical, positional order);
    ``explicit_return`` is ``None`` when the appliance's neutral point
    returns to solid GROUND (node 0, whether via an explicit ``.0`` or
    OpenDSS's own default), or the :class:`Phase` the return conductor is
    tied to (e.g. ``Phase.N`` for a ``.4`` suffix) when it is NOT simply
    ground. :func:`_resolve_wye_return_path` turns this into the appliance's
    :attr:`~pgml.schemas.grid_schema.InjectionAppliance.return_path` so pgml's
    per-node WYE/neutral routing faithfully reproduces OpenDSS's per-element
    return-conductor choice even when the node ALSO carries a ``Phase.N`` row
    from another element.
    """
    bus_name = dss.CktElement.BusNames()[0].split(".")[0].lower()
    node_order = [int(n) for n in dss.CktElement.NodeOrder()]
    phase_nums = node_order[:n_phases]
    phases = [_phase_num_to_enum(pn) for pn in phase_nums]
    explicit_return: Optional[Phase] = None
    if len(node_order) > n_phases:
        return_num = node_order[n_phases]
        if return_num != 0:
            explicit_return = _phase_num_to_enum(return_num)
    return bus_name, phases, explicit_return


def _resolve_wye_return_path(
    *,
    bus_name: str,
    bus_phases: dict[str, list[Phase]],
    explicit_return: Optional[Phase],
) -> str:
    """Return the WYE ``return_path`` (``InjectionAppliance.return_path``) faithful to
    OpenDSS's own per-element return-conductor choice.

    OpenDSS resolves each WYE PC element's return conductor independently: a
    ``.1.2.3.4`` suffix ties the return to the bus's 4th (``Phase.N``) conductor,
    while ``.1.2.3`` (or an explicit ``.0``) returns to TRUE GROUND. pgml's WYE
    incidence is a NODE property (``assembly._incidence.group_appliances``: return
    through the node's ``Phase.N`` row whenever the node carries one), so the
    per-appliance ``return_path`` reproduces OpenDSS's per-element decision even on a
    bus that carries a ``Phase.N`` row from another element:

    - an explicit ``Phase.N`` tie (``.4``) -> ``'neutral'`` (require the neutral);
    - solidly grounded (no explicit tie) on a node that ALSO carries ``Phase.N``
      -> ``'ground'`` (the return stays at true ground even though the node also
      carries a shared neutral);
    - otherwise (a 3-wire node, or a non-neutral explicit conductor) -> ``'auto'``,
      which resolves to ground when the node has no ``Phase.N`` and to the
      neutral when it does.
    """
    if explicit_return == Phase.N:
        return "neutral"
    if explicit_return is None and Phase.N in bus_phases.get(bus_name, []):
        return "ground"
    return "auto"


def _grounded_shunt_phases(dss: Any, n_phases: int) -> Optional[list[Phase]]:
    """Return the phase list for a solidly-grounded WYE shunt (Capacitor/Reactor).

    Both elements are OpenDSS 2-terminal branches whose 2nd terminal defaults
    to the grounded reference; node/conductor index 0 is OpenDSS's single
    UNIVERSAL ground node (never bus-scoped), so checking every terminal-2
    conductor is 0 is sufficient regardless of which bus name was used to
    express it -- including the "grounding reactor" idiom
    (``bus1=busname.k.0``, phases=1), where OpenDSS folds the extra conductor
    into an auto-generated ``bus2=busname.0`` because only one bus string was
    given.

    Returns ``None`` (not convertible as a shunt-to-ground) when: the element
    is DELTA-connected (OpenDSS collapses it to a SINGLE terminal with no
    return path at all -- ``NumTerminals() == 1``, phase-to-phase legs only,
    which ``ShuntAppliance`` cannot represent), or terminal 2 is a genuine
    2-bus reference / not solidly grounded.
    """
    if dss.CktElement.NumTerminals() != 2:
        return None
    node_order = [int(n) for n in dss.CktElement.NodeOrder()]
    if len(node_order) != 2 * n_phases:
        return None
    from_conductors = node_order[:n_phases]
    return_conductors = node_order[n_phases:]
    if any(c != 0 for c in return_conductors):
        return None
    return [_phase_num_to_enum(c) for c in from_conductors]


def _shunt_phase_conductors(dss: Any, n_phases: int) -> Optional[list[Phase]]:
    """Phase list of a single-terminal (DELTA) shunt bank from ``NodeOrder()``.

    A DELTA-connected OpenDSS ``Capacitor``/``Reactor`` collapses to ONE terminal
    (phase-to-phase legs, no ground return): ``NodeOrder()`` is exactly the
    ``n_phases`` phase conductors. Returns ``None`` when that assumption does not
    hold (e.g. a stray ground reference among the phase conductors).
    """
    node_order = [int(n) for n in dss.CktElement.NodeOrder()]
    if len(node_order) < n_phases:
        return None
    conductors = node_order[:n_phases]
    if any(c == 0 for c in conductors):
        return None
    return [_phase_num_to_enum(c) for c in conductors]


def _generator_voltage_regulation(dss, gen_name: str, *, n_phases, node, connection):
    """``VoltageRegulation`` of an OpenDSS ``Generator``, or ``None`` for a PQ model.

    OpenDSS ``model=3`` is the PV terminal: constant ``kW``, constant ``|V|`` at the
    per-unit setpoint ``Vpu``, with the reactive power free between ``Minkvar`` and
    ``Maxkvar`` (OpenDSS resolves both from ``kVA`` and ``PF`` when they are not
    given, and enforces them). Every other ``model`` is a PQ injection.

    ``Vpu`` is per unit of the GENERATOR's own ``kV`` rating -- line-to-line for a
    two- or three-phase machine, line-to-neutral for a single-phase one (the OpenDSS
    ``Load``/``Generator`` convention) -- while the schema's ``v_set_pu`` is per unit
    of the HOST NODE's rated voltage, so the setpoint is re-referred through the two
    line-to-neutral bases. A DELTA machine raises: the regulated row pair is modelled
    for a WYE terminal (see :mod:`pgml.solver`).
    """
    if int(float(dss.Properties.Value("Model"))) != 3:
        return None
    if connection is WindingConnection.DELTA:
        raise ConversionError(
            f"OpenDSS generator {gen_name} is delta-connected (or a one-phase "
            "element across two phases) with model=3 (constant |V|). Voltage "
            "regulation is modelled for a WYE terminal only "
            "-- a delta element's reactive current is shared between two node rows, "
            "so the regulated row pair cannot be formed. Connect it in wye, or use a "
            "PQ generator model."
        )
    v_pu_dss = float(dss.Properties.Value("Vpu"))
    gen_kv = float(dss.Properties.Value("kV"))
    # Generator kV: L-L for >= 2 phases, L-N for a single-phase machine.
    gen_base_ln_v = gen_kv * 1_000.0 / (_SQRT3 if n_phases >= 2 else 1.0)
    node_base_ln_v = float(node_voltage_magnitude(node, plain=True))
    v_set_pu = v_pu_dss * gen_base_ln_v / node_base_ln_v
    if abs(gen_base_ln_v - node_base_ln_v) > 1.0e-6 * node_base_ln_v:
        _logger.info(
            "OpenDSS generator %s is rated %.4g kV on a %.4g kV bus; its model=3 "
            "setpoint Vpu=%.5f is re-referred to the bus base as v_set_pu=%.5f.",
            gen_name,
            gen_kv,
            node_base_ln_v * _SQRT3 / 1_000.0
            if len(node.phases) >= 3
            else node_base_ln_v / 1_000.0,
            v_pu_dss,
            v_set_pu,
        )
    return VoltageRegulation(
        v_set_pu=v_set_pu,
        q_min_var=float(dss.Properties.Value("Minkvar")) * 1_000.0,
        q_max_var=float(dss.Properties.Value("Maxkvar")) * 1_000.0,
    )


def _build_shunt_appliance(
    *,
    id: int,
    name: str,
    node: int,
    mode: PhaseMode,
    native_phases: tuple[Phase, ...],
    conductance_s: float,
    capacitance_f: float,
    inductance_h: Optional[float] = None,
    connection: WindingConnection = WindingConnection.WYE,
) -> ShuntAppliance:
    """Build a :class:`~pgml.schemas.grid_schema.ShuntAppliance`, mode-resolved.

    Under ``SINGLE_PHASE_EQUIV`` the shunt collapses to ``phases=(Phase.A,)``
    with the SAME per-phase ``conductance_s``/``capacitance_f`` scalar (a
    Capacitor/Reactor bank is uncoupled and uniform across phases, so its
    positive-sequence-equivalent value is simply that per-phase value, not a
    sum or a self-minus-mutual reduction). A DELTA bank has no single-phase
    representation, so it folds to the positive-sequence WYE equivalent (a
    balanced delta of per-leg admittance ``y`` presents ``3·y`` per phase).
    Under ``THREE_PHASE`` the (balanced) per-leg value is repeated across every
    phase the element carries; ``connection`` (WYE default, or DELTA for a
    phase-to-phase bank) sets the topology.

    ``inductance_h`` (an inductive leg, e.g. a Reactor) follows the same per-phase
    repetition; its positive-sequence delta equivalent DIVIDES by three, because the
    admittance of an inductance is inverse in ``L``.
    """
    if mode is PhaseMode.SINGLE_PHASE_EQUIV:
        phases = phases_for(mode)
        if connection is WindingConnection.DELTA:
            # Positive-sequence equivalent of a balanced delta bank: Y_wye = 3·Y_leg.
            conductance_s = conductance_s * 3.0
            capacitance_f = capacitance_f * 3.0
            if inductance_h is not None:
                inductance_h = inductance_h / 3.0
        return ShuntAppliance(
            id=id,
            name=name,
            node=node,
            phases=phases,
            conductance_s=[conductance_s] * len(phases),
            capacitance_f=[capacitance_f] * len(phases),
            inductance_h=(
                None if inductance_h is None else [inductance_h] * len(phases)
            ),
        )
    phases = phases_for(mode, native=native_phases)
    n = len(phases)
    return ShuntAppliance(
        id=id,
        name=name,
        node=node,
        phases=phases,
        conductance_s=[conductance_s] * n,
        capacitance_f=[capacitance_f] * n,
        inductance_h=(None if inductance_h is None else [inductance_h] * n),
        connection=connection,
    )


# DSS Loads.Model() code -> human-readable name (for the fallback warning).
_DSS_LOAD_MODEL_NAMES: dict[int, str] = {
    1: "constant P, Q",
    2: "constant impedance",
    3: "constant P, quadratic Q (motor-like)",
    4: "linear P, quadratic Q (motor-like)",
    5: "constant current magnitude",
    6: "constant P, fixed Q",
    7: "constant P, fixed Q impedance",
    8: "ZIPV (custom coefficients)",
}


def _resolve_load_model(
    dss: Any, load_name: str, *, kind: str
) -> tuple[Optional[LoadModel], Optional[ZipCoefficients]]:
    """Map ``Loads.Model()`` to a pgml ``(LoadModel, ZipCoefficients)`` pair.

    - ``1`` (constant P, Q)        -> ``CONST_POWER``.
    - ``2`` (constant impedance)   -> ``CONST_IMPEDANCE``.
    - ``5`` (constant current mag) -> ``CONST_CURRENT`` (both P and Q scale
      linearly with |V|, matching pgml's ``CONST_CURRENT`` ZIP triple exactly).
    - ``8`` (ZIPV)                 -> ``ZipCoefficients`` from the first six
      ``ZipV`` coefficients (``z_p, i_p, p_p, z_q, i_q, p_q``); the 7th ZIPV
      entry (the low-voltage cutoff, below which OpenDSS reverts to constant
      impedance) has no pgml equivalent (the ZIP law applies at every
      voltage) and is NOT modeled -- a warning names the load and cutoff.
    - ``3``/``4``/``6``/``7`` (asymmetric P-vs-Q voltage dependence, e.g.
      motor-like characteristics) have no faithful pgml ZIP equivalent
      (pgml's ``ZipCoefficients`` applies one law to P and Q independently,
      but these codes couple them in ways outside that model) -- falls back
      to ``CONST_POWER`` with a warning naming the model.

    Returns ``(None, None)`` for model 1, since the schema default is already
    ``CONST_POWER`` and there is no need to distinguish an unset ``load_model``
    from one explicitly set to constant power.
    """
    model_code = int(dss.Loads.Model())
    if model_code == 1:
        return None, None
    if model_code == 2:
        return LoadModel.CONST_IMPEDANCE, None
    if model_code == 5:
        return LoadModel.CONST_CURRENT, None
    if model_code == 8:
        zipv = list(dss.Loads.ZipV())
        if len(zipv) < 6:
            _logger.warning(
                "OpenDSS %s '%s' uses Model=8 (ZIPV) but ZipV has only %d "
                "value(s) (need at least 6); falling back to CONST_POWER.",
                kind,
                load_name,
                len(zipv),
            )
            return LoadModel.CONST_POWER, None
        zip_coefficients = ZipCoefficients(
            z_p=zipv[0],
            i_p=zipv[1],
            p_p=zipv[2],
            z_q=zipv[3],
            i_q=zipv[4],
            p_q=zipv[5],
        )
        if len(zipv) >= 7 and zipv[6] > 0.0:
            _logger.warning(
                "OpenDSS %s '%s' uses Model=8 (ZIPV) with a low-voltage "
                "cutoff of %.4g pu (below which OpenDSS reverts to constant "
                "impedance); pgml's ZIP load model has no voltage cutoff (the "
                "ZIP law applies at every voltage) -- this is NOT modeled.",
                kind,
                load_name,
                zipv[6],
            )
        return None, zip_coefficients
    _logger.warning(
        "OpenDSS %s '%s' uses Model=%d (%s), which has no faithful pgml ZIP "
        "equivalent (the P/Q voltage dependence is coupled in a way "
        "`ZipCoefficients` cannot express); converting as CONST_POWER "
        "(Model=1) instead.",
        kind,
        load_name,
        model_code,
        _DSS_LOAD_MODEL_NAMES.get(model_code, "unknown"),
    )
    return LoadModel.CONST_POWER, None


__all__ = ["to_grid"]
