# PLUMED equivalence validation

Run a requested PLUMED comparison for the requested backend(s) from the same initial state. A dual-backend equivalence claim requires both backends and their parity first; an explicitly single-backend comparison must identify that scope. Backend parity alone is not evidence of PLUMED equivalence. Record implementation revisions and artifact hashes and require matching deposition/merge/status sequences in the deterministic state test before claiming algorithmic agreement. Keep relevant local external-reference regression for implementation changes; missing runtime or molecular evidence must remain explicit.

Use two complementary tests for a full scientific-equivalence claim. Neither one alone is sufficient. A requested frozen-CV or deterministic-only check may finish at that stated scope, with molecular/FES equivalence unverified; it must not be presented as the full claim.

1. Deterministic state test: feed the same ordered CV sequence to PLUMED
   `OPES_METAD` or `OPES_METAD_EXPLORE` and pyGAS.  Match initial bias, first
   update skip, deposition steps, logweights, sigma, kernel heights, compressed
   kernel count, bias, forces, zed, neff, and work.  Include periodic-boundary
   merging and an exact restart split.
2. Molecular distribution test: run matched alanine phi/psi simulations with
   the same initial structure, NEP model, temperature, integration time step,
   OPES parameters, logging stride, and FES grid.  Reweight both trajectories
   with `exp(beta * total instantaneous bias)`.  Compare coverage, ESS, basin
   free-energy differences, aligned overlap RMSE/MAE, probability divergence,
   and block convergence.  Independent chaotic trajectories need statistical
   agreement, not frame-by-frame equality.

The canonical indices for the bundled 22-atom alanine example are:

- pyGAS phi `[4,6,8,14]`; PLUMED `TORSION ATOMS=5,7,9,15`
- pyGAS psi `[6,8,14,16]`; PLUMED `TORSION ATOMS=7,9,15,17`

Before long dynamics, compare `evaluate_cv()` against PLUMED driver output on
several frozen structures, including angles near `-pi/pi`.  A sign or atom
order mismatch invalidates the FES comparison.

Record the exact PLUMED version and enabled OPES module.  The implementation
targets PLUMED 2.10 semantics and should retain a regression check against the
locally deployed 2.9.x build.

For restart comparisons, inspect both the OPES implementation and how the MD
host initializes its forces. PLUMED 2.9.4 evaluates and applies bias before
updating the kernels and writing its state. Resuming a host that recomputes
the initial force from the post-deposition kernels can alter the first
integration half-step. Confirm this by replaying the same geometry with
pre- and post-deposition state. Compare algorithm state, the force used by
the integrator, and diagnostics such as cumulative work separately. For
example, the PLUMED 2.9.4 restart state does not carry the cumulative
`CALC_WORK` history. [PLUMED evaluation order](https://github.com/plumed/plumed2/blob/52da2bb76d37dbad0d19f59c6fe0b2ab939e3ded/src/core/PlumedMain.cpp#L995-L999) · [OPES update and state output](https://github.com/plumed/plumed2/blob/52da2bb76d37dbad0d19f59c6fe0b2ab939e3ded/src/opes/OPESmetad.cpp#L1237-L1254)
