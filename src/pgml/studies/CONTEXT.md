# studies — grid-planning studies

Analysis studies that answer a planning question about a grid instead of solving one
operating point. Each study is one module with one entry function taking a `Grid` (plus an
optional `SimulationConfig`) and one frozen result dataclass per output.

Signatures: docstrings / API_INDEX.md. User guide: `docs/pgml/studies/`.

## Codemap

- `impedance.py` — `impedance_scan` / `ImpedanceScan` / `Resonance`: `Z(f) = Y(f)^-1`
  restricted to the requested buses' rows, per-bus phase matrices, positive- and
  zero-sequence impedance, optional transfer matrix, resonance detection.
- `continuation.py` — `pv_curve` / `PVCurve` (pseudo-arc-length continuation through the
  nose) and `qv_curve` / `QVCurve` (fictitious voltage-controlled source swept over a
  setpoint range). The residual, Jacobian inputs, fixed-`λ` solves and reactive-limit
  switching come from `pgml.solver._continuation`; the predictor, corrector, step control
  and event location (nose, reactive-limit switch, `λ` cap) live here.
- `limits.py` — `branch_ratings` (line ampacity from the catalog type's `max_i_a`,
  transformer `s_rated_va` from the component, else its type, as the three-phase total;
  every branch listed),
  `HostingLimits` (voltage band, line phase-conductor / transformer loading, optional
  VUF, THD and neutral loading), and the private `_LimitElements`: the element tables of
  every limit and `evaluate`, the differentiable float64 limit quantities (`v_pu`, `vuf`,
  `thd`, `line_loading`, `neutral_loading`, `transformer_loading`,
  `transformer_terminal_loading`) of a solved state. Hosting and the enhancement study
  both judge through it.
- `hosting.py` — `hosting_capacity` and `HostingCapacity`; the private `_Study` (extended
  grid, batched evaluation, optional injection `plan`) and `_search` (bracket + lockstep
  bisection) that the adoption study reuses.
- `adoption.py` — `adoption_hosting_capacity` / `AdoptionHostingCapacity` (many units
  installed along ordered paths, one scenario per path) and the probabilistic rooftop-PV
  study `pv_hosting_capacity` / `PVHostingConfig` / `PVHostingCapacity` with its helpers
  `pv_connections`, `minimum_load_operating_point`, `draw_pv_paths`.
- `enhancement.py` — `enhancement_sensitivities` and `EnhancementSensitivities`; the
  private `_Problem` (extended grid, leaves, `forward` = solve + stress on the tape, the
  function the gradcheck checks) and `_Forward`.
- `_common.py` — private helpers every study uses: `resolve_complex_dtype` (the `dtype`
  argument), `check_study` (the `"study"` key check of `from_dict`), `live_phases`,
  `resolve_candidates` (default: every bus with a phase conductor and no source) and
  `base_operating_values` / `BaseOperatingPoint` (the `"worst_case"` / `"nameplate"` /
  mapping base of hosting and enhancement).

## Shared conventions

- Inputs are never modified: operating-point adjustments and added devices are made on a
  copy. `device` / `dtype` apply to every tensor operation; every study takes `dtype` as
  `str | torch.dtype` (complex64 or complex128) through `_common.resolve_complex_dtype`.
- Phases in results and phase arguments are the schema value `Phase.value` (`"a"`, `"b"`,
  `"c"`, `"n"`); an argument also accepts a `Phase`, letters case-insensitively.
- The load / generation side is ONE keyword in every study that has one:
  `direction: Literal["load", "generation"]` (`pv_curve`, `hosting_capacity`,
  `enhancement_sensitivities` for its worst-case base), echoed by
  the result field and the `to_dict` key `direction`. (The `"kind"` key of a hosting
  `binding` entry names the limit kind, not the side.)
- Per-phase arrays name the quantity first, the unit last: `q_phase_var`.
- SYSTEM power at the interface, in every representation (`metadata.tags["phase_mode"]`):
  every input and output in W / var / VA and every per-kW / per-kvar sensitivity is the
  three-phase total, scaled through `pgml.representation.system_totals(grid).power_factor`
  (3 on `"single_phase_equiv"`, else 1) exactly where a stored setpoint is set or a solved
  power is read. Hosting: `p_max_w`, `tol_w`, `p_cap_w`, the bracket constants; the
  bisection runs in system watts, so the trial sequence is representation-independent.
  Enhancement: the `p_kw` / `q_kvar` leaves are system kW / kvar. P-V `p_total_w`, Q-V
  `q_var`, `q_phase_var` (the one held phase of a per-phase equivalent carries the
  total, so `q_var = q_phase_var.sum(1)` everywhere), `q_margin_var`. `branch_ratings`
  `s_rated_va` is the three-phase rating. Voltages stay pu, currents A per conductor.
  Setpoint mappings (`base_operating_point` mapping, `operating_point` of the impedance
  scan and of `config`) stay in STORED units: they replace appliance fields. `legacy_ll`
  grids (older converters) read as stored (factor 1), so their line currents remain
  sqrt(3) too large; untagged grids are read by the schema rule (factor 1). Pinned by `tests/studies/test_system_power.py` (one network in four
  representations, `tests/studies/representations.py`).
- Every result has `to_dict()` (JSON-ready: plain lists, ids, units in the key names,
  `None` where JSON would need `NaN`) and `from_dict()`, its inverse. Every top-level
  `to_dict()` carries a `"study"` key naming the entry function (`"impedance_scan"`,
  `"pv_curve"`, `"qv_curve"`, `"hosting_capacity"`, `"enhancement_sensitivities"`);
  nested records (`Resonance`,
  `HostingLimits`) do not. Every top-level `from_dict()` checks that key first
  (`_common.check_study`) and raises `InputError` naming expected and found.
- Complex values serialize as `*_re_<unit>` / `*_im_<unit>` lists.
- Containers follow differentiability: `ImpedanceScan` holds CPU tensors so impedances stay
  on the autograd tape (`to_dict` and resonance detection read values off it); the
  voltage-stability and hosting-capacity results are host numpy arrays because those
  studies are not differentiable (continuation events and feasibility verdicts; they run
  detached). The enhancement results are host numpy arrays too: they ARE gradients,
  taken inside the study.

## Impedance scan decisions an edit must not undo

- The default network is the harmonic power flow's own system matrix at every scan
  frequency (`pgml.solver.harmonic_flow._harmonic_admittance`, the helper behind
  `assemble_harmonic_ybus`, which accepts non-integer orders): passive network, source
  Norton shunt, explicit DER `harmonic_impedance`, device harmonic shunt. `load_shunt` /
  `load_shunt_basis` resolve explicit > `config` > `appliance.harmonic_shunt.*`, so a scan
  matches `simulate` for the same config. `"const_z"` keeps the `assemble_ybus` fold as an
  explicit option. Pinned by `tests/studies/test_impedance_scan_flow_consistency.py`
  (scan == block of `assemble_harmonic_system`'s `Y(h)^-1`).
- The scan has no fundamental solution: device shunts are evaluated at the rated terminal
  voltage (`v1=None`), exact for constant-power devices.
- The source is ALWAYS its Norton impedance (an ideal slack shorts the scan); a
  zero-impedance source is refused, not regularised.
- Generation: the harmonic shunt models follow `appliance.harmonic_shunt.generation_model`;
  `fold_generation` belongs to `"const_z"` only (open by default, matching that policy:
  the const-Z image of an injecting device has a negative conductance) and raises with any
  other model.
- Solve the requested columns (`lu_factor_system` + `solve_factored`, R right-hand sides per
  frequency), never a full inverse. Frequencies chunk against
  `solver.harmonic.system_budget_mb`; only the per-bus diagonal blocks are kept unless
  `transfer=True` (the full `[F, R, R]` block is as large as `Y` when every bus is scanned).
  A tracked scan keeps every chunk on the graph (the budget bounds untracked scans only).
- Numerical singularity is a WARNING from a conditioning lower bound read off the solved
  columns (`max_j ||A^-1 e_j||_1` of the equilibrated `A`), not `estimate_condition`: that
  costs a rebuilt dense equilibrated matrix and measured 27 % of a single-bus sparse scan.
- Under bus fusion the requested rows map through `FusionMap.row_to_reduced`; fused buses
  report identical impedances.
- Resonances need a relative topographic prominence (`min_prominence`, default 0.05):
  neighbour-only extremum tests report rounding noise (54 spurious resonances on a flat
  100-point curve at 1e-15 noise). Plateaus collapse to one extremum; `1/|Z|^2` is formed
  only around peaks (no divide-by-zero on a lossless dip).
- Resonance refinement interpolates `1/|Z|^2` (peaks) and `|Z|^2` (dips), which are
  quadratic near a lightly damped resonance; `ln|Z|` was measured 20x less accurate.

## Continuation invariants

- `λ` multiplies the selected appliances' complex power at the solved voltage; `λ = 1` is
  the base operating point. A scaled generator pinned at a reactive limit keeps its
  reactive power at the limit (split between the scaled and the unscaled plan).
- The arc-length metric is `(x / V_base, λ / max(1, |λ|))`; `λ_ref` is re-based along the
  trace. An RMS-weighted voltage or an absolute `λ` makes the fold numerically sharp on
  stiff grids (nose at large `λ`), where the corrector then fails at any practical step.
- The corrector uses the solver's `_PuConvergence`; a corrector ending inside the floor band
  is accepted (complex64 near the nose), exactly as the solver accepts a stalled iterate.
- After a reactive-limit switch the continuation direction is checked by a trial step: a
  direction that would switch straight back is reversed, which is what turns a switch on
  the lower branch of the limited curve into a limit-induced nose.
- A fold whose bisection fails (a corrector failure inside `locate`) is retaken with a
  halved step; at `step_min` the trace stops with `"nose_unresolved"` and
  `converged=False`, never a silent coarse nose.
- Voltages are phase-to-ground row magnitudes; the QV source is a per-phase wye-to-ground
  regulating terminal. Holding phase-to-neutral needs a neutral-return PV terminal in
  `solver/_pv_bus.py`, which it refuses today.
- Reactive-limit switching is tested at step end points only (documented limitation).

## Hosting capacity decisions an edit must not undo

- `branch_ratings` is the same rule pgd applies when it reports loading; a change here is a
  cross-package contract change.
- Hosting capacity is a lockstep bisection: each step is ONE batched solve, scenario `k` =
  candidate `k` at its trial power. The candidates are inert zero-nameplate devices added
  to a COPY of the grid; the base case and trial powers reach the solver through
  `batch_from_values` (the grid is never mutated).
- The solve goes through the solver directly (`prepare_power_flow` once +
  `solve_power_flow(system=...)`, or `solve_harmonic_flow`) so every `SimulationConfig`
  field applies; `criticality="never"` because non-convergence is an expected verdict.
- Branch currents come from `SolvedState.branch_currents()` built on the batch, which passes
  the solve's fusion map and nodal injection to `assembly.branch_currents`: grids with ideal
  switches must work (test grid `tests/studies/grids.py::lv_feeder_with_switch`).
- Non-convergence counts as a violation. The reported power is the largest VERIFIED
  feasible one; the binding limit is the largest relative excess at the smallest violating
  power, ties within working precision resolved to the first element in row / branch order.
- Base case "no worse than base": an element the converged base case violates is listed
  in `base_violations` and binds only where its relative excess grows by more than the
  tie tolerance (`max(1e-7, 100 eps)`); elements satisfied in the base stay hard. A
  non-converged base reports zero / `convergence` for every candidate. Do not go back to
  "any base violation blocks every candidate": one overloaded cable anywhere made the
  study return nothing.
- The doubling bracket clips its last trial to the cap, so a never-binding candidate
  reports exactly `p_cap_w`.
- Every batched solve is sliced into chunks of `batch_size` scenarios from
  `studies.hosting.batch_budget_mb` (`3 * (2N)^2` real numbers per scenario for the dense
  Newton step); results are identical for any slicing (pinned by a test).
- Line loading checks the PHASE conductors against `max_i_a`; the neutral has its own
  optional limit `HostingLimits.neutral_loading` (fraction of the phase ampacity), binding
  kind `line_neutral`, margin key `neutral_loading`.
- Not differentiable (feasibility is boolean); the search runs under `torch.no_grad()`.
- `HostingLimits.v_rise_max_pu` is judged against the base case's own voltages (stored by
  `set_base`); the base evaluation has zero rise. The enhancement study refuses it (its
  stress is measured from 1 pu).
- Adoption paths: the added power of every bus is continuous and non-decreasing in the
  trial power (partial last unit, proportional scaling beyond the path total); keep it
  so, the bisection relies on it. With the default `plan=None` the single-bus study is
  unchanged (same scenarios, same trial sequence).

## Enhancement sensitivity decisions an edit must not undo

- The stress is built from `_LimitElements.evaluate`, the quantities hosting judges; a
  limit quantity is never recomputed in the study. Keep `_LimitElements` values equal to
  what hosting judged before (A/B of `hosting_capacity(...).to_dict()` across a refactor).
- Utilisation `u` is `0` at the reference (1 pu for the voltage band, zero for loading,
  VUF, THD) and `1` at the limit; stress `max(0, (u - c) / (1 - c))^2`, `c` the onset.
  A voltage bound on the wrong side of 1 pu is refused.
- Sign convention: every enhancement is `dS / d ln k` of an UPGRADE factor `k` (impedance
  `Z / k`, rating `k * rating`), so negative = the upgrade relieves stress, for both
  families. The leaves are `ln k` (impedance via `exp(-ln k)`, rating via
  `exp(ln k)` on the loading); the tap leaf is the ratio itself; injections are kW /
  kvar on zero-power constant-power WYE probe loads added to a copy (load convention).
- All leaves go through `param_overrides` (line R/L, transformer R/L, explicit
  zero-sequence R0/L0, tap) and the operating point, so `simulate` threads the same
  overrides into the branch currents. Lines with a `conductor_geometry` are not scaled
  (`NaN`).
- ONE `torch.autograd.grad` call on all leaves; the power flow differentiates through
  the solver's IFT (`_IFTPowerFlow`). A base that does not converge raises
  `ConvergenceError`; there is no partial result.
- Transformer terminals within the hosting tie tolerance (`max(1e-7, 100 eps)`) count
  with their MEAN in the stress: at a nominal tap without a core branch both terminals
  carry the same loading while their tap slopes differ, and `amax` would pick a side by
  rounding (measured: tap gradient off by about 1 % and flipping with the solve
  tolerance). Hosting keeps the hard max.
- A voltage / THD row of a per-phase equivalent counts `_LimitElements.conductors_per_row`
  (3) times in `S`: it stands for three conductors, and the stress then equals that of
  the phase-domain build of the same network (a `stressed` entry keeps the stress of one
  conductor). Untagged one-phase grids count once (by the schema they are genuine
  single-phase circuits), and so do `legacy_ll` grids. Transformer loading divides the three-phase rating over
  `n_live * conductors_per_row` conductors.
- `limits._sqrt` (zero slope at 0) under every RMS norm and THD: a branch with exactly
  zero current (a cable bridged by a closed switch, both ends fused) otherwise turns
  every gradient through the solve into NaN. The value equals `sqrt`.

## Tests

- Impedance scan: `tests/studies/test_impedance_scan.py` (closed forms, fusion, chunking,
  sparse backend, resonance prominence, contracts),
  `tests/studies/test_impedance_scan_flow_consistency.py`,
  `tests/studies/test_impedance_scan_opendss.py`
  (`-m opendss`, SystemY inverse), `tests/differentiability/test_impedance_scan_gradcheck.py`,
  `tests/gpu/test_impedance_scan_parity.py`.
- Continuation: `tests/studies/test_continuation.py` (closed forms on a two-bus feeder,
  plain Newton solves on an unbalanced feeder, four-wire QV convention, unresolved nose,
  serialization, inputs),
  `tests/gpu/test_studies_continuation_parity.py`.
- System power across representations: `tests/studies/test_system_power.py`.
- Hosting capacity: `tests/studies/test_hosting.py` (closed forms, serial `simulate`
  reference, every limit kind, base-case violations, slicing, round trip), `tests/studies/test_limits.py`, shared test
  grids in `tests/studies/grids.py`, `tests/gpu/test_hosting_parity.py`.
- Enhancement: `tests/studies/test_enhancement.py` (central differences of every
  sensitivity family, hosting agreement of the quantities, nominal-tap kink, zero-current
  branch, bases, harmonic, complex64, contracts),
  `tests/differentiability/test_enhancement_gradcheck.py` (float64 gradcheck of
  `_Problem.forward`), `tests/gpu/test_enhancement_parity.py`.
