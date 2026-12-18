"""Numerics fingerprint: the bit-identity guard of the fit loop and the queries.

Fits two small flows, one tabular and one with an image source, with ``fit``
and with ``fit_jointly``. It also fits each flow of ``statedict_smoke.SPECS``
and one with a centered ``VC`` with ``fit`` and validation, and the all-``LS``
chain with ``fit_classical``. Per flow it records one hash of the state dict,
one hash of its sorted tensor bytes without keys, the summed log-likelihood,
the sum of a seeded sample and the sum of a seeded abduction.

``fingerprint_baseline.txt`` holds the reference output. Its first line names
the CPU and the torch build it was recorded on: the fits are bit-reproducible
only there. ``tests/test_statedict_stability.py`` compares every line.

Usage:  uv run python tests/tools/fingerprint.py > tests/tools/fingerprint_baseline.txt
"""

# %% imports ---------------------------------------------------------------------------
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from statedict_smoke import SPECS

from tramdag import (
    CI,
    CS,
    LS,
    VC,
    CausalFlowDAG,
    ContinuousNode,
    I,
    OrdinalNode,
    SourceNode,
    load_npy,
)
from tramdag.networks import CNN

# %% global variables ------------------------------------------------------------------
TABULAR = ["x1", "x2", "o", "y"]

SOURCE = ["img", "x1", "y"]

CENTERED_VC = {
    "X1": ContinuousNode(),
    "T": OrdinalNode(2, LS("X1")),
    "Y": ContinuousNode(CS("X1") + VC("X1", t="T", propensity="ps")),
}


# %% private functions -----------------------------------------------------------------
def _rename(key):
    return key.replace(".likelihood.", ".ut.").replace(
        ".input_transform.", ".input_scale."
    )


def _hash_keys(flow):
    m = hashlib.sha256()
    for k, v in sorted((_rename(k), v) for k, v in flow.state_dict().items()):
        m.update(k.encode())
        m.update(v.detach().cpu().numpy().tobytes())
    return m.hexdigest()[:12]


def _hash_values(flow):
    m = hashlib.sha256()
    for b in sorted(
        v.detach().cpu().numpy().tobytes() for v in flow.state_dict().values()
    ):
        m.update(b)
    return m.hexdigest()[:12]


def _frame(n=300):
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=n)
    x2 = x1 + rng.normal(size=n)
    o = rng.integers(0, 3, size=n)
    y = x2 + 0.5 * o + rng.normal(size=n)
    img = rng.normal(size=(n, 1, 8, 8)).astype("float32")
    folder = Path(tempfile.mkdtemp())
    np.save(folder / "img.npy", img)
    frame = pd.DataFrame(
        {"x1": x1, "x2": x2, "o": o, "y": y, "img": np.arange(n, dtype=float)}
    )
    return frame, folder / "img.npy"


def _tabular_spec():
    return {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=(8,), input_transform="MinMax")),
        "o": OrdinalNode(3, I()),
        "y": ContinuousNode(LS("x1") + CS("x2", "o", units=(8,))),
    }


def _source_spec(path):
    return {
        "img": SourceNode(load_npy(path)),
        "x1": ContinuousNode(),
        "y": ContinuousNode(LS("x1") + CS("img", net=CNN)),
    }


def _record(out, label, flow, df):
    out[label] = _hash_keys(flow)
    out[f"{label}/vals"] = _hash_values(flow)
    out[f"{label}/lp"] = float(flow.log_prob(df).sum())


def _spec_frame(spec, n=200):
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        {
            name: rng.integers(0, node.levels, size=n)
            if isinstance(node, OrdinalNode)
            else rng.normal(size=n)
            for name, node in spec.items()
        }
    ).assign(ps=rng.uniform(0.2, 0.8, size=n))


def _record_queries(out, label, flow, df):
    _record(out, label, flow, df)
    out[f"{label}/sample"] = float(flow.sample(50, seed=3).to_numpy().sum())
    out[f"{label}/abduct"] = float(flow.abduct(df, seed=4).to_numpy().sum())


def platform_id():
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return f"{cpu.replace(' ', '_')}/torch-{torch.__version__}"


# %% public functions ------------------------------------------------------------------
def fingerprint():
    torch.set_num_threads(1)
    df, path = _frame()
    out = {"platform": platform_id()}
    for mode in ["fit", "fit_jointly"]:
        flow = CausalFlowDAG(_tabular_spec(), seed=0)
        getattr(flow, mode)(
            df[TABULAR], epochs=3, batch_size=64, seed=1, validation_split=0.2
        )
        _record(out, f"tab/{mode}", flow, df[TABULAR])
        out[f"tab/{mode}/sample"] = float(flow.sample(50, seed=3).to_numpy().sum())
        flow = CausalFlowDAG(_source_spec(path), seed=0)
        getattr(flow, mode)(
            df[SOURCE], epochs=2, batch_size=64, seed=1, validation_split=0.2
        )
        _record(out, f"src/{mode}", flow, df[SOURCE])
    for name, spec in {**SPECS, "vc_centered": lambda: CENTERED_VC}.items():
        data = _spec_frame(spec())
        flow = CausalFlowDAG(spec(), seed=0)
        flow.fit(data, epochs=2, batch_size=32, seed=1, validation_split=0.2)
        _record_queries(out, f"{name}/fit", flow, data)
    data = _spec_frame(SPECS["ls_chain"]())
    flow = CausalFlowDAG(SPECS["ls_chain"](), seed=0)
    flow.fit_classical(data)
    _record_queries(out, "ls_chain/fit_classical", flow, data)
    return out


def main():
    for k, v in fingerprint().items():
        print(k, v)
    return 0


# %% main ------------------------------------------------------------------------------
if __name__ == "__main__":
    sys.exit(main())
