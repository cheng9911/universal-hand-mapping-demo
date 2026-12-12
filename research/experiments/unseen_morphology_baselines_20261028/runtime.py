"""Explicit experiment-local dependencies before inherited runtime packages."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'work/unseen_morphology_baselines_20261028'
for p in reversed([WORK/'dependencies', WORK/'upstream/pytorch3d', WORK/'upstream/Semantics2Hands', WORK/'upstream/dex-retargeting/src']):
    sys.path.insert(0, str(p))
# Existing visualization-only packages; versions/provenance recorded by audit.
for p in ['/usr/lib/python3/dist-packages']:
    if p not in sys.path:
        sys.path.append(p)
