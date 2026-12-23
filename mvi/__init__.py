"""Mergeable Vector Index research prototype.

Flat proximity graph (Vamana/HNSW-layer-0 style) with an instrumented
distance counter so merge and search costs are measured in distance
computations, independent of implementation speed.
"""
