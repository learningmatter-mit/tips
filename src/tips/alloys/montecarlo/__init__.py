"""Configurational Monte Carlo for binary-alloy miscibility gaps on a fixed parent lattice.

A cell of N sites holds A and B atoms; n is the number of B atoms.  The walk samples configurations sigma with weight
exp(-beta G(sigma)) times a bias that depends on n alone, using flips (n -> n +- 1) and swaps (fixed n).  Every flip
proposal, accepted or rejected, measures the free energy between n and n +- 1:

    exp(-beta [F(n+1) - F(n)]) = (N - n) / (n + 1) < exp(-beta dG_flip) >_n .

Bennett's acceptance ratio over both directions of every edge, chained along n, gives the cell free energy F(n), and
the equal-weight rule on F(n) - dmu n gives the phases.  The distribution at fixed n is canonical for any bias.

- ``lattice``: fcc cells and their neighbor tables; ``bar``: Bennett's ratio; ``phases``: the equal-weight rule;
- ``sampler``: the flat-histogram walker; ``estimator``: F(n) and the binodal from its flip records;
- ``relaxed``: UMA-relaxed cells with TIP's G, the walker and the run storage; ``lockstep`` relaxes many walkers in
  batched calls; ``run_relaxed`` plans and runs the walks (command line);
- ``kernels``, ``surrogate``: compiled walks of cluster expansions on large cells (used by calibration.lattice_mc);
  ``tc_pipeline``: the composition cumulants, whose crossing across cell sizes is the critical point.
"""
