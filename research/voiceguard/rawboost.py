"""RawBoost algo 8 (parallel convolutive + impulsive noise) with the defaults of main_itw.py,
which is the augmentation the authors used to train the In-the-Wild checkpoint.

The signal processing is the authors' RawBoost.py, loaded unchanged from the Nes2Net
repository. The module is loaded lazily so the object can be sent to DataLoader workers.
"""
import importlib.util
import os

import numpy as np

# Defaults of the argparse options in Nes2Net/main_itw.py.
DEFAULTS = dict(N_f=5, nBands=5, minF=20, maxF=8000, minBW=100, maxBW=1000, minCoeff=10,
                maxCoeff=100, minG=0, maxG=0, minBiasLinNonLin=5, maxBiasLinNonLin=20, P=10, g_sd=2)


def _rand_range(x1, x2, integer):
    """Upstream randRange returns a 1-element array and later calls int()/float() on it, which
    NumPy 2 rejects. Same draw, returned as a Python scalar."""
    y = float(np.random.uniform(low=x1, high=x2, size=(1,))[0])
    return int(y) if integer else y


class RawBoost:
    def __init__(self, nes2net_dir, sr=16000):
        self.path = os.path.join(nes2net_dir, "RawBoost.py")
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"{self.path} not found: set --nes2net to the Nes2Net repository")
        self.sr, self._rb = sr, None

    def __getstate__(self):
        return dict(self.__dict__, _rb=None)

    def _module(self):
        if self._rb is None:
            spec = importlib.util.spec_from_file_location("rawboost_upstream", self.path)
            self._rb = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self._rb)
            self._rb.randRange = _rand_range
        return self._rb

    def __call__(self, x):
        rb, a = self._module(), DEFAULTS
        f1 = rb.LnL_convolutive_noise(x, a["N_f"], a["nBands"], a["minF"], a["maxF"], a["minBW"], a["maxBW"],
                                      a["minCoeff"], a["maxCoeff"], a["minG"], a["maxG"],
                                      a["minBiasLinNonLin"], a["maxBiasLinNonLin"], self.sr)
        f2 = rb.ISD_additive_noise(x, a["P"], a["g_sd"])
        return rb.normWav(f1 + f2, 0).astype("float32")
