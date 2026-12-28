"""QHA training queries in large batches, for ``precompute_training_queries --fast``.

CachedResponseProvider spends most of its time in scipy ``leastsq`` fits. FastQueryBuilder fits all states of an
epoch together, with the provider's own state sampler, label nodes and reference fits. The fits run MINPACK's
operations in scipy's order (tips.fit.cache.qha_exact), so the queries are the same.
"""

from __future__ import annotations

from .builder import BUILDER_VERSION, FastQueryBuilder

__all__ = ["BUILDER_VERSION", "FastQueryBuilder"]
