#!/usr/bin/env python3
"""examples/paper_numbers_MIX26.json of the release, from the paper's rate-and-shape output at three generators.

    python make_paper_numbers_g3.py ../../output_g3_G3X9s0N6000/G3X9s0N6000/rate_shape/three_bands_G3X9s0_lin.npz \
        ../../release/examples/paper_numbers_MIX26.json

It reads the output with read_paper() of the release's examples/reproduce_paper.py, which checks that the output
is the paper's (linear mixture, box 'full', the DELPHI bins, the factors of examples/data/convention_factors_MIX26.json),
and writes every key of its LAYOUT, the numbers reproduce_paper.py --stage MIX26 compares with, as floats written
with repr, so that the file holds the output's numbers to the last bit.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.join(HERE, '..', '..', 'release')
sys.path[:0] = [REL, os.path.join(REL, 'examples')]
import reproduce_paper as rp            # noqa: E402
from gentune import mixture             # noqa: E402

src, out = sys.argv[1], sys.argv[2]
P = rp.read_paper(src, rp.FACTORS['MIX26'], mixture.GENERATORS3)
d = {'about': ("Rate-and-shape predictions of the paper's application at three generators (MIX26, the G3X "
               f"mixture), from {os.path.basename(src)}. Conditional thrust moments are fitted first, followed "
               "by exact matching to the calculated window rate, separately for Sherpa, Herwig and Pythia. Every "
               "theory variation changes both together. The same 2000 parameter points, seed 11, with Herwig's "
               "shower coupling up to 0.119 (gentune.bands.PRIOR_MIX26) and the shares "
               "from the paper's prior; default tunes and a third each at the central point. Means follow "
               "observables; twenty DELPHI bins follow gentune.bands.PAPER_THRUST_BINS. conv_ entries apply each "
               "generator's fixed measurement factors before mixing."),
     'observables': list(rp.OBS)}
for key in rp.LAYOUT:
    d[key] = [float(v) for v in P[key]]
with open(out, 'w') as f:
    json.dump(d, f, indent=1)
print(f'wrote {out}: {len(rp.LAYOUT)} keys')
