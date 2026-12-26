"""Which shapes to measure to learn the whole Work / U-charge landscape with the
fewest measurements (used by run_landscape.py). No objective and no U-charge
limit: the only constraint is the voltage range of the Bernstein coefficients,
which bounds the rise itself (it never leaves the range of its coefficients).

Model: two Gaussian processes, of log(W/W_lin + 0.1) and log(U charge / linear),
over the rise's voltage at n evenly spaced times (as plots/landscape.py; in the
blind test of 25 Dec 2026 these coordinates predicted better than the coefficients).

"The whole landscape" is the population draw_shapes() describes, in equal parts:
  box     every coefficient uniform (average voltage mostly mid-range)
  level   average voltage spread evenly over the range, from barely to fully switching
  edge    each coefficient at a bound with probability 1/2: the extremes
Each batch (LandscapeSampler.next_batch):
  test      random shapes of that population. Predicted before they are measured, so
            their errors are an unbiased measure of how good the landscape is
  learn     shapes that most reduce the expected variance averaged over the whole
            population, not just at the shape itself (maximum-variance sampling
            would spend itself on the corners). Chosen one after the other,
            each knowing the ones before it
  highest   shapes likely to have the highest work (upper confidence bound)
"""

import warnings

import numpy as np
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .waveform import rise_voltage

W_SHIFT = 0.1
W_FLOOR = 0.01  # lowest W/W_lin + W_SHIFT used in the log (W can be slightly negative: zero-offset error)
U_WEIGHT = 0.5  # weight of the U-charge landscape against the Work one when choosing shapes
UCB = 2.0


def draw_shapes(count: int, points: int, low: float, high: float, seed: int) -> np.ndarray:
    """count shapes (Bernstein coefficients) of the population above, shuffled."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # Sobol balance: count is not a power of 2
        unit = qmc.Sobol(points + 1, seed=seed).random(count)
    rng = np.random.default_rng(seed)
    span = high - low
    shapes = low + span * unit[:, :points]
    kind = rng.permutation(np.arange(count) % 3)
    level = kind == 1
    target = (low + span * unit[level, points])[:, None]
    deviation = shapes[level] - shapes[level].mean(axis=1, keepdims=True)
    # shrunk, never clipped, so the average is exactly the target
    room = np.minimum((high - target[:, 0]) / deviation.max(axis=1), (target[:, 0] - low) / -deviation.min(axis=1))
    shapes[level] = target + deviation * np.minimum(1.0, room)[:, None]
    edge = np.flatnonzero(kind == 2)
    at_bound = rng.random((edge.size, points)) < 0.5
    share_high = rng.random((edge.size, 1))  # from mostly low to mostly high
    bounds = np.where(rng.random((edge.size, points)) < share_high, high, low)
    shapes[edge] = np.where(at_bound, bounds, shapes[edge])
    return np.clip(shapes, low, high)


class LandscapeSampler:
    def __init__(self, points: int, low: float, high: float, seed: int, candidates: int = 4000, reference: int = 1500):
        self.points, self.low, self.high, self.seed = points, low, high, seed
        s = np.linspace(0.0, 1.0, points)
        self._to_nodes = np.array([rise_voltage(row, s, "bernstein") for row in np.eye(points)])
        self.candidates = draw_shapes(candidates, points, low, high, seed + 1)
        self.reference = draw_shapes(reference, points, low, high, seed + 2)
        self._tests = draw_shapes(2000, points, low, high, seed + 3)
        self._tests_used = 0
        self._batches = 0
        self.shapes = np.empty((0, points))
        self.work = np.empty(0)
        self.u = np.empty(0)
        self.gps = None

    def nodes(self, shapes) -> np.ndarray:
        return np.atleast_2d(shapes) @ self._to_nodes

    def initial(self, count: int) -> np.ndarray:
        """Space-filling start, with the two flat extremes (highest and lowest voltage throughout)."""
        shapes = draw_shapes(count, self.points, self.low, self.high, self.seed)
        shapes[0], shapes[1] = self.high, self.low
        return shapes

    def set_data(self, shapes, work_norm, u_norm) -> None:
        """All measurements so far (their references may have moved), then refit."""
        self.shapes = np.asarray(shapes, dtype=float)
        self.work, self.u = np.asarray(work_norm, dtype=float), np.asarray(u_norm, dtype=float)
        x = self.nodes(self.shapes)
        targets = (np.log(np.maximum(self.work + W_SHIFT, W_FLOOR)), np.log(np.maximum(self.u, 0.05)))
        starts = [None, None] if self.gps is None else [gp.kernel_ for gp in self.gps]
        self.gps = [self._fit(x, y, start) for y, start in zip(targets, starts)]

    @staticmethod
    def _fit(x, y, start):
        kernel = start or (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(x.shape[1]), (0.05, 50.0), nu=2.5)
                           + WhiteKernel(1e-3, (1e-6, 1.0)))
        gp = GaussianProcessRegressor(kernel, normalize_y=True, random_state=0,
                                      n_restarts_optimizer=2 if start is None else 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return gp.fit(x, y)

    def predict(self, shapes) -> dict:
        """W/W_lin and U ratio, and the sd of the fitted logs (one measurement's scatter included)."""
        x = self.nodes(shapes)
        (w, w_sd), (u, u_sd) = (gp.predict(x, return_std=True) for gp in self.gps)
        return {"W_pred": np.exp(w) - W_SHIFT, "W_sd_log": w_sd, "U_pred": np.exp(u), "U_sd_log": u_sd}

    def next_batch(self, learn: int, test: int, highest: int) -> tuple[np.ndarray, list[str]]:
        """(shapes, purpose of each), shuffled."""
        tests = self._tests[self._tests_used:self._tests_used + test]
        self._tests_used += test
        fixed = list(tests)
        if highest:
            pool = np.vstack([self.candidates, self._near_highest()])
            p = self.predict(pool)
            score = np.log(p["W_pred"] + W_SHIFT) + UCB * p["W_sd_log"]
            for _ in range(highest):  # far enough apart to be different shapes
                taken = np.vstack([self.shapes, *[f[None] for f in fixed]])
                distance = np.sqrt(((self.nodes(pool)[:, None] - self.nodes(taken)[None]) ** 2).mean(axis=2)).min(axis=1)
                fixed.append(pool[np.where(distance > 0.1, score, -np.inf).argmax()])
        shapes = fixed + self._most_informative(learn, np.array(fixed).reshape(-1, self.points))
        purposes = ["test"] * len(tests) + ["highest"] * highest + ["learn"] * learn
        self._batches += 1
        order = np.random.default_rng([self.seed, self._batches]).permutation(len(shapes))
        return np.array(shapes)[order], [purposes[i] for i in order]

    def _near_highest(self) -> np.ndarray:
        rng = np.random.default_rng([self.seed, self._batches, 1])
        top = self.shapes[np.argsort(self.work)[-5:]]
        steps = rng.normal(0.0, 0.25, (400, self.points))
        return np.clip(top[rng.integers(0, len(top), 400)] + steps, self.low, self.high)

    def _most_informative(self, count: int, already: np.ndarray) -> list[np.ndarray]:
        """Greedy: each shape is the one that most lowers the posterior variance
        averaged over the reference population. The variance does not depend on
        the measured values, so a whole batch can be chosen before measuring it."""
        cand, ref, data = self.nodes(self.candidates), self.nodes(self.reference), self.nodes(self.shapes)
        given = self.nodes(already) if len(already) else np.empty((0, self.points))
        state = []
        for gp, weight in zip(self.gps, (1.0, U_WEIGHT)):
            signal, noise = gp.kernel_.k1, gp.kernel_.k2.noise_level
            seen = np.vstack([data, given])
            chol = np.linalg.cholesky(signal(seen) + noise * np.eye(len(seen)))
            a, b = np.linalg.solve(chol, signal(seen, cand)), np.linalg.solve(chol, signal(seen, ref))
            state.append([weight, noise, signal, signal(cand, ref) - a.T @ b, signal.diag(cand) - (a ** 2).sum(axis=0), a])
        chosen = []
        for _ in range(count):
            gain = sum(w * (cov ** 2).mean(axis=1) / (np.maximum(var, 1e-12) + noise)
                       for w, noise, _, cov, var, _ in state)
            gain[chosen] = -np.inf
            best = int(gain.argmax())
            chosen.append(best)
            for item in state:  # condition on the chosen shape
                weight, noise, signal, cov, var, a = item
                own = signal(cand, cand[best:best + 1])[:, 0] - a.T @ a[:, best]
                scale = np.sqrt(max(own[best], 1e-12) + noise)
                row = own / scale
                item[3] = cov - np.outer(row, cov[best] / scale)
                item[4] = var - row ** 2
                item[5] = np.vstack([a, row])
        return [self.candidates[i] for i in chosen]
