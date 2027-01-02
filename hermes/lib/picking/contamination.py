""" Contamination scoring, kept separate from detection (Section 7).

Detection answers "is there a compact signal here"; this answers "should I trust
it as a particle". They are deliberately decoupled, because the properties that
make a detection significant — compact, isotropic, reproducible, high contrast —
are exactly the properties of a gold bead. An algorithm that scores on those
alone will call gold a particle, so contamination needs its own evidence:

* carbon edges and filaments are locally one-directional (high coherence) and
  their signal keeps growing with radius (local dimension toward 1);
* gold is far brighter than the surrounding candidate population and has a hard
  edge (high peak-to-surround), unlike a soft projection;
* aggregates grow with radius (dimension toward 2) and are oversized.

Every penalty is soft and in [0,1]; none is a hard veto, and they are combined
multiplicatively into the final score so an uncertain candidate is down-weighted
rather than deleted. The cap below is what makes that sentence true rather than
aspirational: a candidate whose contamination evidence is overwhelming still keeps
30% of its score, and it is the operating point of the pipeline that decides
whether it is published, not this module.
"""
from __future__ import annotations

import numpy as np

#: The most contamination can take off a candidate. See the module docstring: this
#: is what "never a hard veto" costs and buys.
MAX_PENALTY = 0.7
#: Fewer candidates than this and there is no population to be an outlier from.
MIN_POPULATION = 20


def _ramp(x, lo, hi):
    """0 below lo, 1 above hi, linear between."""
    return np.clip((np.asarray(x) - lo) / (hi - lo + 1e-9), 0.0, 1.0)


def contamination_penalty(coherence, dimension, amp, sharpness, sigma,
                          amp_ref=None):
    """Return (penalty, gold, edge) arrays in [0,1].

    `amp` is the detection response (a contrast proxy). `amp_ref` is the amplitude
    of a normal particle of THIS dataset, which only a model fitted over a block of
    micrographs can supply: without it gold is not judged at all, and the two
    shape-based penalties (which are absolute and need no reference) are the whole
    of the answer.

    That is a measured concession, not a convenience. Compared against the
    candidates of its own micrograph, "far brighter than the particle population"
    is answered by whatever the population happens to be: on a micrograph whose
    other detections are noise peaks, the best particle in it is the outlier, and
    the rule deleted the cleanest detection of a clean image - which is what the
    recall of the whole pipeline was actually waiting for. Brightness is evidence
    against a background, and a background is a thing a block measures and a single
    micrograph cannot.
    """
    coherence = np.asarray(coherence); dimension = np.asarray(dimension)
    amp = np.asarray(amp); sharpness = np.asarray(sharpness)
    n = len(amp)
    if amp_ref is None:
        rel = np.zeros_like(amp)
    else:
        rel = amp / max(float(amp_ref), 1e-6)

    # carbon / filament: anisotropic AND locally extended (dimension toward 1). The
    # dimension factor protects compact particles, which can read high-coherence by
    # noise alone: they fail the "extended" test and are left untouched.
    edge = _ramp(coherence, 0.5, 0.9) * _ramp(dimension, 0.35, 0.9)
    # gold: extreme contrast relative to the particle population, and compact.
    # Measured on simulation, gold sits at rel~4.6 while particles stay under ~1.5,
    # so this is a clean separation; it is a SOFT penalty, so a genuinely bright
    # particle is down-weighted, not deleted (Section 7: never a hard veto).
    compact = 1.0 - _ramp(dimension, 0.15, 0.7)
    # Gold is an outlier of the particle population of the dataset, so it needs
    # that population to exist: with no reference passed in, gold is silent.
    gold = _ramp(rel, 2.0, 3.5) * compact if amp_ref is not None else np.zeros(n)
    # aggregate: oversized / space-filling (dimension toward 2)
    aggregate = _ramp(dimension, 1.1, 1.8)

    penalty = np.minimum(
        MAX_PENALTY, 1.0 - (1.0 - edge) * (1.0 - gold) * (1.0 - aggregate))
    return penalty, gold, edge
