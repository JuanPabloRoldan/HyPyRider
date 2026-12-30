# aerotherm v0.1: file handoff between HyPyRider and the TPS code

Status: proposal. Neither code writes or reads it yet. `aerotherm.py` validates a folder and converts it to
the inputs today's `ablate` app takes. `test_aerotherm.py` has 4 tests, all passing.

The codes exchange files and never import each other. One folder is one case. SI units throughout.
Suggested owner of this spec and validator: the TPS repo. HyPyRider keeps a pinned copy and runs `check` in CI.

## Aero to TPS

**case.json**: `schema_version`, `source`, `commit`, `gas_model`, `heating_method`, `frame`, `notes`.

**stations.csv**, one row per body point:
`station_id, region, x_m, y_m, z_m, nx, ny, nz, s_m, R_nose_m`
- `region`: `leading_edge`, `lower`, `upper` or `coupon`. The normal is unit length and points out of the body.
- `s_m`: running length from the leading edge. `R_nose_m` is required at a leading edge and blank elsewhere.

**trajectory.csv** (optional; for provenance): `t_s, altitude_m, V_m_s, alpha_deg, p_inf_Pa, T_inf_K`

**heating.csv**, one row per time and station, linear in time between rows:

| column | meaning |
|---|---|
| `CH0_kg_m2_s` | unblown film coefficient, rho_e u_e C_H0 |
| `h_r_J_kg` | recovery enthalpy; air at 298.15 K is zero |
| `p_w_Pa` | absolute wall pressure |
| `q_rad_W_m2` | absorbed shock-layer radiation, 0 if neglected |
| `bl_state` | `laminar`, `turbulent`, `transitional` or `prescribed` |

The TPS side computes `q_conv = Omega(B') * CH0 * (h_r - h_w)`, so blowing and re-radiation belong to it alone.
The aero side must not apply either one.

Why not a heat flux: q(t) is only valid for the wall temperature it was computed at. `CH0`, `h_r` and `p_w` are also
the surface inputs in Ablation Workshop test series 2, Table 1 (https://core.ac.uk/download/232566679.pdf).
That paper does not state its enthalpy datum. 298.15 K is our assumption.

## TPS to aero (proposed; no reader or writer yet)

**response.csv**: `t_s, station_id, T_w_K, T_bond_K, recession_m, mdot_g_kg_m2_s, mdot_c_kg_m2_s`

**summary.csv**: `station_id, material, thickness_m, T_bond_max_K, T_w_max_K, recession_max_m, areal_mass_kg_m2, status`
- `status`: `ok`, `over_limit` or `outside_model`. Use `outside_model` where 1-D conduction does not hold,
  such as a leading edge whose radius is comparable to the TPS thickness.
- Leave recession columns blank, not zero, until recession is modelled.

## What today's ablate cannot take

Read from `vega/ablate` at moose-mailbox 21e7653:
- `recovery_temperature` is one constant, but it varies along a trajectory. The BC declares it controllable. The
  `SurfaceEnergyBalanceFlux` postprocessor does not, so a MOOSE Control would leave the energy budget inconsistent.
- `h0 = q_cw / (cp_e (T_r - T_ref))` is singular as T_r approaches 300 K. The converter sets q to 0 there and counts
  any heated points it drops.
- There is no time-dependent wall pressure and no radiation input.

Cleanest fix: have the BC and the postprocessor take `CH0(t)`, `h_r(t)`, `p_w(t)` and `q_rad(t)` as MOOSE Functions.

## Examples
- `examples/ablation_workshop_2_1`: published boundary condition, passes `check`. Good first shared test.
- `examples/hypyrider_m10_today`: what HyPyRider can fill now. It fails `check` on purpose, because there is no heating
  model. Its pressures use the corrected ray-angle lookup, not HyPyRider's current output.
