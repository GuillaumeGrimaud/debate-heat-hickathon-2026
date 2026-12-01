# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Emotion audit: certify and explain claims about parliamentary emotionality, for ANY scorer.

A *claim* says "group B is more (or less) emotional than group A on one axis" (valence or arousal),
where groups are parliaments, chambers or periods. The audit recomputes the gap under several tests
(controls, stability, placebo masking, composition, input noise, provided NRC reference) and explains
it (model-agnostic word shift through a linear surrogate, and a composition decomposition).

The scorer is pluggable: a table of per-speech scores (any model), optionally plus a callable
`score(texts, lang) -> array (n, 2)` that enables the tests needing re-scoring (placebo, input noise).
"""
