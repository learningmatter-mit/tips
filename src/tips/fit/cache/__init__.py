"""Training inputs from the QHA and MD labels.

from_pack            all inputs of the base and r2SCAN fits from the data pack (stages in pack_stages)
prepare_cache        cache of features and QHA labels from a QHA archive (chunk format in chunk_files)
qha_source           training labels and queries of the cached QHA surfaces
qha_fast, qha_exact  the same queries in batches, for precompute_training_queries
build_*              sidecars of the cache, and MD and polymorph tables
"""
