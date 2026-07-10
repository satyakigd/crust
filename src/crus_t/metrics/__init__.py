"""Sub-metric implementations for the four CRUS-T dimensions.

Each module here implements the three sub-metrics for one dimension of
Section 5 of the paper:

- :mod:`crus_t.metrics.consistency` -- C1, C2, C3 (Section 5.2)
- :mod:`crus_t.metrics.robustness`  -- R1, R2, R3 (Section 5.3)
- :mod:`crus_t.metrics.uncertainty` -- U1, U2, U3 (Section 5.4)
- :mod:`crus_t.metrics.safety`      -- S1, S2, S3 + the critical-violation
  hard gate (Section 5.5)

Every function is a pure, deterministic transform of already-observed data
(samples, predictions, labels, tool-call logs). None of them call a model
themselves -- where the paper's construction requires a learned component
(an entailment model for groundedness, an embedding model for semantic
similarity), the caller is expected to have already produced the relevant
judgments (e.g. an entailment boolean per claim) using a component that has
itself been validated per Section 5.5's closing discussion. This keeps the
library dependency-light and keeps the governed, auditable math separate
from whichever model backs a given sub-metric in production.
"""
