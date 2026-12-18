"""The seeded state-dict smoke and the numerics fingerprint as tests.

`tests/tools/statedict_smoke.py` records four seeded flows' parameters; the
first test compares the current build bit-for-bit, so a refactor that reorders
parameter construction (tests pass, pinned experiment centers move) fails
HERE instead of in a replication.

`tests/tools/fingerprint.py` runs short seeded fits and the queries
``log_prob``, ``sample`` and ``abduct``; the second test compares its output
line by line with `fingerprint_baseline.txt`, so a change of the fit loop or
of a query draw fails here too.

Linux-only: the baselines are recorded on Linux, and seeded draws are only
bit-reproducible within one platform/BLAS build (Windows CI measurably
differs) — the Linux CI jobs still carry the state-dict tripwire. The fits
also depend on the CPU's vector instructions, so the fingerprint test runs
only on the CPU and torch build named in the first line of its baseline.
"""

# %% imports ---------------------------------------------------------------------------
import importlib
import sys
from pathlib import Path

import pytest

# %% global variables ------------------------------------------------------------------
TOOLS = Path(__file__).parent / "tools"
sys.path.insert(0, str(TOOLS))
_smoke = importlib.import_module("statedict_smoke")
_fingerprint = importlib.import_module("fingerprint")
BASELINE, build = _smoke.BASELINE, _smoke.build

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="bit-exact baseline is Linux-recorded"
)


# %% public functions ------------------------------------------------------------------
def test_seeded_state_dicts_match_the_recorded_baseline():
    import torch

    assert BASELINE.exists(), "baseline missing — run statedict_smoke.py"
    baseline = torch.load(BASELINE, weights_only=True)
    current = build()
    for name, params in baseline.items():
        assert set(current[name]) == set(params), f"{name}: key layout changed"
        for k, v in params.items():
            assert torch.equal(v, current[name][k]), f"{name}: {k} differs"


def test_seeded_fits_and_queries_match_the_fingerprint():
    lines = (TOOLS / "fingerprint_baseline.txt").read_text().splitlines()
    baseline = dict(line.split(" ", 1) for line in lines)
    if baseline["platform"] != _fingerprint.platform_id():
        pytest.skip(f"fingerprint recorded on {baseline['platform']!r}")
    current = {k: str(v) for k, v in _fingerprint.fingerprint().items()}
    assert current == baseline
