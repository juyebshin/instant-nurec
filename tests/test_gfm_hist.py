"""tools/gfm/hist.py: per-Gaussian readouts of lifted class histograms (G-05b plan Step 2)."""

import numpy as np

from tools.gfm.hist import ANY_CHANNEL, N_CHANNELS, readouts


def _hist(rows):
    H = np.zeros((len(rows), N_CHANNELS))
    for i, (counts, seen) in enumerate(rows):
        H[i, : len(counts)] = counts
        H[i, ANY_CHANNEL] = seen
    return H


def test_readouts_values():
    H = _hist([([3.0, 1.0, 0.0], 8.0),   # two classes seen, half the seen area labelled
               ([0.0, 0.0, 0.5], 0.5),   # one class, below tau_w = 1
               ([0.0, 0.0, 0.0], 0.0)])  # never seen
    r = readouts(H, n_classes=3, tau_w=1.0)
    np.testing.assert_allclose(r["weight"], [4.0, 0.5, 0.0])
    np.testing.assert_allclose(r["p"][0], [0.75, 0.25, 0.0])
    np.testing.assert_allclose(r["p"][1], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(r["p"][2], [1 / 3] * 3)  # no evidence: uniform, flagged unknown
    np.testing.assert_allclose(r["sem_logits"], np.log(r["p"].astype(np.float64) + 1e-6), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(r["entropy"], [-(0.75 * np.log(0.75) + 0.25 * np.log(0.25)), 0.0, np.log(3)],
                               rtol=1e-6)
    np.testing.assert_allclose(r["labelled_frac"], [0.5, 1.0, 0.0])
    assert r["unknown"].tolist() == [False, True, True]


def test_readouts_all_zero_and_negative_zero():
    H = np.zeros((4, N_CHANNELS))
    H[1, 0] = -0.0
    H[2, 1] = -1e-12  # gradient round-off on a never-hit Gaussian
    r = readouts(H, n_classes=5)
    assert np.isfinite(r["sem_logits"]).all() and np.isfinite(r["entropy"]).all()
    assert (r["weight"] == 0).all() and r["unknown"].all()
    np.testing.assert_allclose(r["p"].sum(1), 1.0)


def test_tau_w_threshold():
    H = _hist([([1.0], 2.0), ([0.999], 2.0)])
    assert readouts(H, n_classes=1, tau_w=1.0)["unknown"].tolist() == [False, True]
    assert readouts(H, n_classes=1, tau_w=0.25)["unknown"].tolist() == [False, False]
