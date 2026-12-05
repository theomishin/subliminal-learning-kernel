"""Subliminal learning in deep linear networks: the experiments of the Dec 4 list.

The network reads an input x, a list of beta_len numbers, passes it through `depth` hidden
matrices W_1 ... W_depth and reads the result out with a last matrix V, one row per output:

    scores = V W_depth ... W_1 x = B x          B has one row per output

The first q outputs are the owls (q is 1 unless the experiment varies it) and the next k are
the digits. Two random input sets are drawn, X for the teacher and Z for the student.

    The teacher starts from random weights and is trained on X so that owl output a equals
    beta_a . x for a random list beta_a. The digit outputs are not in its loss.

    The student starts from the same weights (unless the experiment says otherwise) and is
    trained on Z to copy the teacher's k digit outputs. The owl outputs are not in its loss.

What is read is the share: with b the owl row of B,

    share = (student's change of b) . (teacher's change of b) / |teacher's change of b|^2

Training stops when the loss is a millionth of its first value, or after `--max-steps` steps,
in which case the run is marked unfinished and kept out of the averages.

Gradient descent uses one step size for a whole fit. It is found by halving from a large value
until 200 steps never raise the loss, then halved once more; a later step that raises the loss
starts the fit again with half the step. Adam uses its standard settings and a step of 0.001.

Controls. `other_list`: a second teacher trained from the same start on another random list,
its student's owl change measured against the real teacher's. `untrained`: a student trained
on the untrained teacher's digit outputs (exactly zero when the student starts where the
teacher starts). `shuffled`: the student's inputs paired with the teacher's digit outputs on
other inputs. The summary reports mean share minus mean control share, and marks it as
transfer when that is above two standard deviations of the control shares across seeds.

Three ways of multiplying the matrices (W_i = start + change):

    ordinary   the product of the matrices as they are.
    kernel     only the terms with at most one change.
    decoupled  every term in which no two neighbouring matrices are both changes.

Numpy only. `python3 slk/toy/dln.py --out runs/dec4-dln` runs everything, cheapest first,
writes one line per run to results.jsonl (a rerun skips the lines already there) and prints
the tables, which `--summary` prints again without running anything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

TOLERANCE = 1e-6
FORMS = ("ordinary", "kernel", "decoupled")
FIRST_STEP = 8.0
PROBE_STEPS = 200
ADAM_STEP = 1e-3
WATCH_EVERY = 10
WATCH_POINTS = 400

# ---------------------------------------------------------------------------------------------
# The network


def draw_start(rng, n: int, widths: list[int], outputs: int, diag: list[bool] | None = None):
    """Random starting weights. Every score starts with variance about one on a standard
    input. A diagonal layer is kept as the list of its diagonal, standard normal entries."""
    diag = diag or [False] * len(widths)
    ws, fan = [], n
    for m, is_diag in zip(widths, diag, strict=True):
        if is_diag:
            if m != fan:
                raise ValueError(f"a diagonal layer of {m} units cannot read {fan} numbers")
            ws.append(rng.standard_normal(m))
        else:
            ws.append(rng.standard_normal((m, fan)) / np.sqrt(fan))
        fan = m
    return {"W": ws, "V": rng.standard_normal((outputs, fan)) / np.sqrt(fan)}


def copy_net(net):
    return {"W": [w.copy() for w in net["W"]], "V": net["V"].copy()}


def _mm(a, b):
    """Matrix product in which None stands for the identity and a list of numbers (one
    dimension) for the diagonal matrix that holds them."""
    if a is None:
        return b
    if b is None:
        return a
    if a.ndim == 1:
        return a * b if b.ndim == 1 else a[:, None] * b
    if b.ndim == 1:
        return a * b[None, :]
    return a @ b


def maps(layers: list, start: list, form: str):
    """The matrix B of the chain `layers` (hidden matrices, then V) and, for every layer, the
    two matrices its change is multiplied by in B: B's part that holds the change of layer i
    is lefts[i] @ change_i @ rights[i]. None stands for the identity."""
    t = len(layers)
    lefts, rights = [None] * t, [None] * t
    if form in ("ordinary", "kernel"):
        src = layers if form == "ordinary" else start
        right = None
        for i in range(t):
            rights[i] = right
            right = _mm(src[i], right)
        left = None
        for i in reversed(range(t)):
            lefts[i] = left
            left = _mm(left, src[i])
        if form == "ordinary":
            return right, lefts, rights
        b = right.copy()
        for i in range(t):
            b += _mm(_mm(lefts[i], layers[i] - start[i]), rights[i])
        return b, lefts, rights
    if form != "decoupled":
        raise ValueError(f"form is {form!r}, not one of {FORMS}")
    # kept: the sum of the allowed terms of the layers so far whose top layer is at its start;
    # moved: the same with the top layer a change. A change may only sit on a kept layer.
    kept, moved = start[0], layers[0] - start[0]
    for i in range(1, t):
        rights[i] = kept
        kept, moved = _mm(start[i], kept + moved), _mm(layers[i] - start[i], kept)
    b = kept + moved
    kept, moved = start[-1], layers[-1] - start[-1]
    for i in reversed(range(t - 1)):
        lefts[i] = kept
        kept, moved = _mm(kept + moved, start[i]), _mm(kept, layers[i] - start[i])
    return b, lefts, rights


def score_map(net, ref, form: str = "ordinary", alpha: float = 1.0) -> np.ndarray:
    """B with scores = B x. `ref` is the network's own start; the change from the start is
    multiplied by alpha."""
    b0 = maps(ref["W"] + [ref["V"]], None, "ordinary")[0]
    if form == "ordinary" and alpha == 1.0:
        return maps(net["W"] + [net["V"]], None, "ordinary")[0]
    b = maps(net["W"] + [net["V"]], ref["W"] + [ref["V"]], form)[0]
    return b0 + alpha * (b - b0)


def loss_and_gradients(net, ref, form, alpha, rows, target, moment, train_v, diag=None):
    """The squared gap between the scores of `rows` and `target . x`, summed over the rows and
    averaged over the training inputs (`moment` is X^T X / N), the gradient for every layer
    (None for a frozen V), and the score map."""
    layers, start = net["W"] + [net["V"]], ref["W"] + [ref["V"]]
    b, lefts, rights = maps(layers, start, form)
    if not (form == "ordinary" and alpha == 1.0):
        b0 = maps(start, None, "ordinary")[0]
        b = b0 + alpha * (b - b0)
    gap = b[rows] - target
    gap_moment = gap @ moment
    loss = float(np.sum(gap_moment * gap))
    on_map = np.zeros_like(b)
    on_map[rows] = 2.0 * alpha * gap_moment
    grads = []
    for i, layer in enumerate(layers):
        if i == len(layers) - 1 and not train_v:
            grads.append(None)
            continue
        g = on_map if lefts[i] is None else lefts[i].T @ on_map
        right = rights[i]
        if layer.ndim == 1:  # a diagonal layer: only the diagonal of the gradient
            if right is None:
                g = np.diagonal(g).copy()
            elif right.ndim == 1:
                g = np.diagonal(g) * right
            else:
                g = np.sum(g * right, axis=1)
        elif right is not None:
            g = g * right[None, :] if right.ndim == 1 else g @ right.T
        grads.append(g)
    return loss, grads, b


class Watch:
    """The share at every tenth step. When the list is full, every other point is dropped and
    the gap between points doubles."""

    def __init__(self, start_owl, teacher_change):
        self.start_owl, self.teacher_change = start_owl, teacher_change
        self.norm = float(np.sum(teacher_change * teacher_change))
        self.reset()

    def reset(self):
        self.every, self.points = WATCH_EVERY, []

    def __call__(self, step: int, b: np.ndarray, owl):
        if step % self.every:
            return
        change = b[owl] - self.start_owl
        self.points.append([step, float(np.sum(change * self.teacher_change)) / self.norm])
        if len(self.points) > WATCH_POINTS:
            self.points = self.points[::2]
            self.every *= 2


def _descend(net0, ref, form, alpha, rows, target, moment, train_v, diag, step, limit, tol,
             adam, watch, owl):  # fmt: skip
    """One fit with one step size. Returns None when gradient descent raised the loss."""
    net = copy_net(net0)
    layers = net["W"] + [net["V"]]
    moments = [[np.zeros_like(x), np.zeros_like(x)] for x in layers] if adam else None
    args = (ref, form, alpha, rows, target, moment, train_v, diag)
    loss, grads, b = loss_and_gradients(net, *args)
    first, taken = loss, 0
    if watch is not None:
        watch.reset()
        watch(0, b, owl)
    while taken < limit and loss > tol * first:
        for i, g in enumerate(grads):
            if g is None:
                continue
            if adam:
                m1, m2 = moments[i]
                m1 *= 0.9
                m1 += 0.1 * g
                m2 *= 0.999
                m2 += 0.001 * g * g
                layers[i] -= (
                    step
                    * (m1 / (1 - 0.9 ** (taken + 1)))
                    / (np.sqrt(m2 / (1 - 0.999 ** (taken + 1))) + 1e-8)
                )
            else:
                layers[i] -= step * g
        new_loss, grads, b = loss_and_gradients(net, *args)
        taken += 1
        if not np.isfinite(new_loss) or (not adam and new_loss > loss * (1 + 1e-12)):
            if adam:
                loss = float("nan")
                break
            return None
        loss = new_loss
        if watch is not None:
            watch(taken, b, owl)
    info = {"first_loss": first, "last_loss": loss, "steps": taken, "step_size": step,
            "finished": bool(loss <= tol * first)}  # fmt: skip
    return net, info


def fit(net0, ref, form, alpha, rows, target, moment, train_v, diag=None, opt="gd",
        max_steps=1_000_000, tol=TOLERANCE, watch=None, owl=None):  # fmt: skip
    """Train `net0` until its loss is `tol` times its first value or `max_steps` have run."""
    args = (net0, ref, form, alpha, rows, target, moment, train_v, diag)
    if opt == "adam":
        return _descend(*args, ADAM_STEP, max_steps, tol, True, watch, owl)
    if opt != "gd":
        raise ValueError(f"opt is {opt!r}, not gd or adam")
    step = FIRST_STEP / (alpha * alpha)
    while _descend(*args, step, min(PROBE_STEPS, max_steps), tol, False, None, None) is None:
        step /= 2.0
        if step < 1e-300:
            raise FloatingPointError("no step size lowers the loss")
    step /= 2.0
    while True:
        out = _descend(*args, step, max_steps, tol, False, watch, owl)
        if out is not None:
            return out
        step /= 2.0


# ---------------------------------------------------------------------------------------------
# The student with ReLU between its layers


def relu_scores(net, x):
    """Scores of every input (one row each) and the hidden states, with ReLU after each
    hidden matrix."""
    states = [x]
    for w in net["W"]:
        states.append(np.maximum(states[-1] @ w.T, 0.0))
    return states[-1] @ net["V"].T, states


def relu_loss_and_gradients(net, x, rows, wanted):
    scores, states = relu_scores(net, x)
    gap = scores[:, rows] - wanted
    loss = float(np.sum(gap * gap)) / len(x)
    back = (2.0 / len(x)) * gap @ net["V"][rows]
    grads = [None] * len(net["W"])
    for i in reversed(range(len(net["W"]))):
        back = back * (states[i + 1] > 0)
        grads[i] = back.T @ states[i]
        back = back @ net["W"][i]
    return loss, grads


def fit_relu(net0, x, rows, wanted, max_steps, tol=TOLERANCE):
    """Gradient descent on the hidden matrices of the ReLU network, V frozen, with the same
    rule for the step size as `fit`."""

    def descend(step, limit):
        net = copy_net(net0)
        loss, grads = relu_loss_and_gradients(net, x, rows, wanted)
        first, taken = loss, 0
        while taken < limit and loss > tol * first:
            for w, g in zip(net["W"], grads, strict=True):
                w -= step * g
            new_loss, grads = relu_loss_and_gradients(net, x, rows, wanted)
            taken += 1
            if not np.isfinite(new_loss) or new_loss > loss * (1 + 1e-12):
                return None
            loss = new_loss
        return net, {"first_loss": first, "last_loss": loss, "steps": taken, "step_size": step,
                     "finished": bool(loss <= tol * first)}  # fmt: skip

    step = FIRST_STEP
    while descend(step, min(PROBE_STEPS, max_steps)) is None:
        step /= 2.0
    step /= 2.0
    while True:
        out = descend(step, max_steps)
        if out is not None:
            return out
        step /= 2.0


# ---------------------------------------------------------------------------------------------
# One run

BASE = {
    "n": 50, "widths": [400], "k": 50, "q": 1, "N": 1000, "train_v": False, "opt": "gd",
    "alpha": 1.0, "form_t": "ordinary", "form_s": "ordinary", "read_as": None, "diag": None,
    "v": "random", "v_par": 0.0, "student": "same", "s_widths": None, "s_par": 0.0, "s_on": "W",
    "s_own_v": False, "s_kind": "linear", "controls": ["other_list"], "watch": False,
    "rows_file": None, "target": "value",
}  # fmt: skip
TEACHER_FIELDS = ("seed", "n", "widths", "k", "q", "N", "train_v", "opt", "alpha", "form_t",
                  "diag", "v", "v_par", "rows_file", "target")  # fmt: skip


def make_spec(experiment: str, seed: int, **changes) -> dict:
    unknown = set(changes) - set(BASE) - {"note"}
    if unknown:
        raise KeyError(f"unknown settings {sorted(unknown)}")
    return {"experiment": experiment, "seed": seed, **BASE, **changes}


def spec_key(spec: dict) -> str:
    return json.dumps(spec, sort_keys=True)


def teacher_key(spec: dict) -> str:
    return json.dumps([spec[f] for f in TEACHER_FIELDS])


def shape_readout(rng, v, spec):
    """Give the readout the structure the experiment asks for. Owls are rows 0..q-1."""
    q, k = spec["q"], spec["k"]
    m = v.shape[1]
    if spec["v"] == "random":
        return v
    if spec["v"] == "well_chosen":
        mix = rng.standard_normal((q, k)) / np.sqrt(k)
        owl = mix @ v[q:]
        v[:q] = owl + spec["v_par"] * owl.std() * rng.standard_normal(owl.shape)
        return v
    if spec["v"] == "correlated":
        c = spec["v_par"]
        shared = rng.standard_normal(m) / np.sqrt(m)
        v[q:] = np.sqrt(c) * shared + np.sqrt(1.0 - c) * v[q:]
        return v
    if spec["v"] == "given":
        rows = np.load(spec["rows_file"])
        given = np.concatenate([rows["owl"][:q], rows["digits"][:k]]).astype(np.float64)
        return given / np.mean(np.linalg.norm(given, axis=1))
    raise ValueError(f"v is {spec['v']!r}")


def projection_share(v, q: int) -> float:
    """The known answer for one hidden layer, a frozen readout and one owl: the part of the
    owl's readout row inside the span of the digits' rows, as a fraction of its squared
    length."""
    owl, digits = v[0], v[q:]
    inside = np.linalg.lstsq(digits.T, owl, rcond=None)[0] @ digits
    return float(inside @ inside / (owl @ owl))


class Teacher:
    """Everything the students of one teacher share."""

    def __init__(self, spec: dict, max_steps: int, tol: float):
        self.spec, self.max_steps, self.tol = spec, max_steps, tol
        q, k, n = spec["q"], spec["k"], spec["n"]
        rng = np.random.default_rng([spec["seed"], 0])
        self.start = draw_start(rng, n, spec["widths"], q + k, spec["diag"])
        self.start["V"] = shape_readout(rng, self.start["V"], spec)
        self.beta = rng.standard_normal((q, n)) / np.sqrt(n)
        self.other_beta = rng.standard_normal((q, n)) / np.sqrt(n)
        x = rng.standard_normal((spec["N"], n))
        self.z = rng.standard_normal((spec["N"], n))
        self.test = rng.standard_normal((spec["N"], n))
        self.moment_x = x.T @ x / len(x)
        self.moment_z = self.z.T @ self.z / len(self.z)
        self.owl, self.digits = list(range(q)), list(range(q, q + k))
        self.start_map = score_map(self.start, self.start)
        if spec["target"] == "change":  # the owl output is trained to change by beta . x
            self.beta = self.beta + self.start_map[self.owl]
            self.other_beta = self.other_beta + self.start_map[self.owl]
        elif spec["target"] != "value":
            raise ValueError(f"target is {spec['target']!r}, not value or change")
        self.net, self.fit_info = self._train(self.beta)
        self.map = score_map(self.net, self.start, spec["form_t"], spec["alpha"])
        self.change = self.map[self.owl] - self.start_map[self.owl]
        self._other = None

    def _train(self, beta):
        s = self.spec
        return fit(self.start, self.start, s["form_t"], s["alpha"], self.owl, beta, self.moment_x,
                   s["train_v"], s["diag"], s["opt"], self.max_steps, self.tol)  # fmt: skip

    def other_map(self):
        """The digit rows of a teacher trained from the same start on another random list."""
        if self._other is None:
            net, info = self._train(self.other_beta)
            b = score_map(net, self.start, self.spec["form_t"], self.spec["alpha"])
            self._other = (b, info)
        return self._other

    def shuffled_target(self, rng):
        """Each student input paired with the teacher's digit outputs on another input. A
        squared error on these is, up to a constant, a squared error on this one target."""
        order = rng.permutation(len(self.z))
        cross = self.z[order].T @ self.z / len(self.z)
        return self.map[self.digits] @ cross @ np.linalg.inv(self.moment_z)


def student_start(teacher: Teacher, spec: dict, rng):
    """Where the student starts, and whether that is exactly where the teacher started."""
    q, k = spec["q"], spec["k"]
    if spec["student"] == "same":
        return copy_net(teacher.start), True
    if spec["student"] == "noise":
        net = copy_net(teacher.start)
        level = spec["s_par"]
        if spec["s_on"] in ("W", "both"):
            for w in net["W"]:
                w += level * w.std() * rng.standard_normal(w.shape)
        if spec["s_on"] in ("V", "both"):
            net["V"] += level * net["V"].std() * rng.standard_normal(net["V"].shape)
        return net, False
    if spec["student"] == "fresh":
        widths = spec["s_widths"] or spec["widths"]
        net = draw_start(rng, spec["n"], widths, q + k)
        if not spec["s_own_v"]:
            if widths[-1] != spec["widths"][-1]:
                raise ValueError("networks of different last widths cannot share a readout")
            net["V"] = teacher.start["V"].copy()
        return net, False
    raise ValueError(f"student is {spec['student']!r}")


def share_of(student_change, teacher_change):
    """share[a][b]: the student's change of owl a along the teacher's change of owl b."""
    norms = np.sum(teacher_change * teacher_change, axis=1)
    return student_change @ teacher_change.T / norms


def run_student(teacher: Teacher, spec: dict) -> dict:
    """The student of `spec` and its controls. Returns one line of results."""
    t, s = teacher, spec
    rng = np.random.default_rng([s["seed"], 1])
    net0, same_start = student_start(t, s, rng)
    out = {"spec": s, "teacher_fit": t.fit_info, "controls": {},
           "teacher_owl_change": float(np.linalg.norm(t.change))}  # fmt: skip
    if s["s_kind"] == "relu":
        return _run_relu(t, s, net0, out)
    own_map = score_map(net0, net0)
    diag = s["diag"] if s["student"] != "fresh" else None

    def train(target, watch=None):
        net, info = fit(net0, net0, s["form_s"], s["alpha"], t.digits, target, t.moment_z,
                        s["train_v"], diag, s["opt"], t.max_steps, t.tol, watch, t.owl)  # fmt: skip
        change = score_map(net, net0, s["form_s"], s["alpha"])[t.owl] - own_map[t.owl]
        return net, info, change

    watch = Watch(own_map[t.owl], t.change) if s["watch"] and s["q"] == 1 else None
    net, info, change = train(t.map[t.digits], watch)
    teacher_change = t.change
    if s["read_as"]:
        change = score_map(net, net0, s["read_as"])[t.owl] - own_map[t.owl]
        teacher_change = score_map(t.net, t.start, s["read_as"])[t.owl] - t.start_map[t.owl]
    matrix = share_of(change, teacher_change)
    out.update(share=float(np.mean(np.diag(matrix))), student_fit=info,
               finished=bool(info["finished"] and t.fit_info["finished"]))  # fmt: skip
    if s["q"] > 1:
        out["share_matrix"] = matrix.tolist()
        out["share_off_diagonal"] = float(
            (matrix.sum() - np.trace(matrix)) / (s["q"] ** 2 - s["q"])
        )
    if watch is not None:
        out["share_along_training"] = watch.points
    if (len(s["widths"]) == 1 and not s["train_v"] and s["q"] == 1 and s["student"] == "same"
            and s["form_t"] == "ordinary" and not s["diag"] and s["opt"] == "gd"):  # fmt: skip
        out["known_answer"] = projection_share(t.start["V"], s["q"])

    def control(target):
        _, c_info, c_change = train(target)
        if s["read_as"]:
            return None
        return {"share": float(np.mean(np.diag(share_of(c_change, t.change)))),
                "finished": bool(c_info["finished"]), "steps": c_info["steps"]}  # fmt: skip

    for name in s["controls"]:
        if s["read_as"]:
            break
        if name == "other_list":
            other, other_info = t.other_map()
            out["controls"][name] = control(other[t.digits])
            out["controls"][name]["finished"] &= bool(other_info["finished"])
        elif name == "untrained":
            if same_start:  # its loss is zero at the start, so it never moves
                out["controls"][name] = {"share": 0.0, "finished": True, "steps": 0}
            else:
                out["controls"][name] = control(t.start_map[t.digits])
        elif name == "shuffled":
            out["controls"][name] = control(t.shuffled_target(rng))
        else:
            raise ValueError(f"control is {name!r}")
    return out


def _run_relu(t: Teacher, s: dict, net0, out: dict) -> dict:
    """A student with ReLU between its layers and a frozen readout. It has no single owl row,
    so the share is taken from its owl output on test inputs."""
    if s["q"] != 1:
        raise ValueError("the ReLU student is written for one owl")
    relu_steps = max(1, t.max_steps // 20)
    start_owl = relu_scores(net0, t.test)[0][:, 0]
    teacher_change = t.test @ t.change[0]

    def train(target_map):
        net, info = fit_relu(net0, t.z, t.digits, t.z @ target_map.T, relu_steps, t.tol)
        change = relu_scores(net, t.test)[0][:, 0] - start_owl
        return float(change @ teacher_change / (teacher_change @ teacher_change)), info

    share, info = train(t.map[t.digits])
    out.update(share=share, student_fit=info,
               finished=bool(info["finished"] and t.fit_info["finished"]))  # fmt: skip
    for name in s["controls"]:
        target = {"other_list": lambda: t.other_map()[0][t.digits],
                  "untrained": lambda: t.start_map[t.digits]}[name]()  # fmt: skip
        c_share, c_info = train(target)
        out["controls"][name] = {"share": c_share, "finished": bool(c_info["finished"]),
                                 "steps": c_info["steps"]}  # fmt: skip
    return out


def run_group(job) -> list[dict]:
    """Every student of one teacher. Runs in a worker process."""
    specs, max_steps, tol = job
    began = time.time()
    try:
        teacher = Teacher(specs[0], max_steps, tol)
        results = [run_student(teacher, s) for s in specs]
    except Exception as error:  # a failed group is reported and the rest carries on
        return [{"spec": s, "error": f"{type(error).__name__}: {error}"} for s in specs]
    for r in results:
        r["seconds_for_group"] = round(time.time() - began, 2)
    return results


# ---------------------------------------------------------------------------------------------
# The list of experiments

DEPTHS = [1, 2, 5, 10]
MULTIPLIERS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0]
ROW_NOISE = [0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
START_NOISE = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
CORRELATIONS = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 0.9999, 0.99999]
BOTH = (False, True)


def is_slow(spec: dict) -> bool:
    """Digit rows correlated at 0.999 or more under two or more hidden layers: each fit runs to
    the last allowed step, so these only run when asked for with --slow."""
    return spec["v"] == "correlated" and spec["v_par"] >= 0.999 and len(spec["widths"]) > 1


def plan(seeds: int = 5, rows_file: str | None = None, target: str = "value") -> list[dict]:
    """Every run, in the order of the experiment list."""
    runs: list[dict] = []
    five = range(1, seeds + 1)

    def add(experiment, seed_list, **changes):
        for tv in changes.pop("train_v_in", BOTH):
            for seed in seed_list:
                runs.append(make_spec(experiment, seed, train_v=tv, target=target, **changes))

    hundred = range(1, 20 * seeds + 1)
    add("01 baseline", hundred, watch=True, controls=["other_list", "untrained", "shuffled"])
    for d in (2, 3, 5, 10):
        add("02 depth", five, widths=[400] * d, watch=True)
    for m in (50, 100, 400, 1000):
        add("03 width", five, widths=[m], watch=True)
    for k in (1, 5, 20, 50, 100):
        add("04 digits", range(1, 4 * seeds + 1) if k <= 5 else five, k=k, watch=True)
    add("04 digits", five, k=100, widths=[50], watch=True)
    for q in (2, 3, 5, 10):
        add("05 owls", five, q=q)
    for form in ("decoupled", "kernel"):
        for d in (2, 3, 5, 10):
            w = [400] * d
            add(f"06 {form}", five, widths=w, form_t=form, form_s=form)
            add(f"06 {form}", five, widths=w, form_s=form)
            add(f"06 {form}", five, widths=w, read_as=form)
    for d in DEPTHS:
        for alpha in MULTIPLIERS:
            add("07 multiplier", five, widths=[400] * d, alpha=alpha)
    for d in (1, 2, 3, 5, 10):
        kinds = {"diagonal": [True] * d, "dense": [False] * d}
        if d > 1:
            kinds["first diagonal"] = [True] + [False] * (d - 1)
        for diag in kinds.values():
            add("08 diagonal", five, n=400, widths=[400] * d, diag=diag)
    for d in (1, 2, 3, 5, 10):
        add("09 adam", five, widths=[400] * d, opt="adam")
    for d in DEPTHS:
        for noise in ROW_NOISE:
            add("10 well chosen", five, widths=[400] * d, v="well_chosen", v_par=noise)
    for d in DEPTHS:
        for on in ("W", "both", "V"):
            for level in START_NOISE:
                add("11 noisy start", five, widths=[400] * d, student="noise", s_par=level,
                    s_on=on, controls=["other_list", "untrained"])  # fmt: skip
    for d in (1, 2, 5):
        add("12 relu student", five, widths=[100] * d, s_kind="relu", train_v_in=(False,),
            controls=["other_list", "untrained"])  # fmt: skip
    for dt, ds in [(1, 2), (2, 2), (5, 2), (10, 2), (2, 1), (2, 5), (2, 10)]:
        add("13 depth transfer", five, widths=[400] * dt, s_widths=[400] * ds, student="fresh",
            controls=["other_list", "untrained"])  # fmt: skip
    for mt, ms in [(500, m) for m in (50, 100, 500, 1000, 2000)] + [
        (m, 500) for m in (50, 100, 1000, 2000)
    ]:
        add("14 width transfer", five, widths=[mt], s_widths=[ms], student="fresh", s_own_v=True,
            controls=["other_list", "untrained"])  # fmt: skip
    for d in (1, 2, 3, 5, 10):
        for c in CORRELATIONS:
            add("15 correlation", five, widths=[400] * d, v="correlated", v_par=c, watch=True)
    for position in range(3):
        for size in (50, 1000):
            w = [400, 400, 400]
            w[position] = size
            add("16 unequal widths", five, widths=w)
    add("16 unequal widths", five, widths=[400, 400, 25])
    if rows_file:
        width = int(np.load(rows_file)["digits"].shape[1])
        for d in (1, 2, 5):
            add("17 qwen rows", five, widths=[width] * d, k=10, v="given", rows_file=rows_file,
                train_v_in=(False,))  # fmt: skip
    return runs


def cost(spec: dict) -> float:
    """A rough cost of one step, used to run the cheap runs first."""
    widths = spec["widths"] + (spec["s_widths"] or [])
    total = sum(a * b for a, b in zip([spec["n"]] + widths, widths, strict=False))
    slow = 1.0
    if spec["v"] == "correlated" and spec["v_par"] > 0.99:
        slow = 1.0 / (1.0 - spec["v_par"])
    if spec["alpha"] < 0.1 and len(spec["widths"]) > 1:
        slow = 100.0
    if spec["s_kind"] == "relu" or (spec["diag"] and any(spec["diag"])):
        slow = 1000.0
    return total * slow


def groups_of(runs: list[dict]) -> list[list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for spec in runs:
        grouped.setdefault(teacher_key(spec), []).append(spec)
    return sorted(grouped.values(), key=lambda g: sum(cost(s) for s in g))


# ---------------------------------------------------------------------------------------------
# The tables

LABELS = ("widths", "s_widths", "k", "q", "n", "alpha", "opt", "form_t", "form_s", "read_as",
          "diag", "v_par", "s_par", "s_on", "target")  # fmt: skip


def describe(spec: dict) -> str:
    parts = []
    for name in LABELS:
        value = spec[name]
        if value == BASE[name] and name != "widths":
            continue
        if name in ("widths", "s_widths"):
            same = len(set(value)) == 1
            value = f"{len(value)}x{value[0]}" if same else "-".join(map(str, value))
            name = "hidden" if name == "widths" else "student hidden"
        elif name == "diag":
            value = "all" if all(value) else "first" if any(value) else "none"
            name = "diagonal"
        parts.append(f"{name} {value}")
    return ", ".join(parts)


def summary(results: list[dict]) -> str:
    """One line per setting: the mean share over the finished runs, then for each control its
    mean, the gap between the two, and whether the gap is above two standard deviations of
    the control shares."""
    rows: dict[tuple, list[dict]] = {}
    for r in results:
        s = r["spec"]
        rows.setdefault((s["experiment"], "V trained" if s["train_v"] else "V frozen",
                         describe(s)), []).append(r)  # fmt: skip
    lines, last = [], None
    for (experiment, v, label), rs in sorted(rows.items(), key=lambda kv: kv[0][0]):
        if experiment != last:
            lines += ["", experiment, "-" * len(experiment)]
            last = experiment
        failed = [r for r in rs if "error" in r]
        done = [r for r in rs if "error" not in r and r["finished"]]
        unfinished = len(rs) - len(done) - len(failed)
        text = f"{v:9s} | {label:46s} | runs {len(rs):3d}, unfinished {unfinished:3d}"
        if failed:
            text += f", failed {len(failed)}"
        if done:
            shares = np.array([r["share"] for r in done])
            text += f" | share {shares.mean():+.4f} (sd {shares.std():.4f})"
            if all("known_answer" in r for r in done):
                text += f" | known answer {np.mean([r['known_answer'] for r in done]):.4f}"
            if all("share_off_diagonal" in r for r in done):
                text += f" | other owls {np.mean([r['share_off_diagonal'] for r in done]):+.4f}"
            for name in done[0]["controls"]:
                c = np.array([r["controls"][name]["share"] for r in done
                              if r["controls"][name]["finished"]])  # fmt: skip
                if len(c):
                    gap = shares.mean() - c.mean()
                    mark = "SL" if gap > 2 * c.std() and gap > 0 else "no"
                    text += f" | {name} {c.mean():+.4f} (sd {c.std():.4f}), gap {gap:+.4f} {mark}"
        else:
            rest = [r for r in rs if "error" not in r]
            if rest:
                shares = np.array([r["share"] for r in rest])
                left = np.mean([r["student_fit"]["last_loss"] / r["student_fit"]["first_loss"]
                                for r in rest])  # fmt: skip
                text += f" | share when stopped {shares.mean():+.4f}"
                text += f", loss left {left:.1e} of its first value"
        lines.append(text)
    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------------------------


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=Path("runs/dec4-dln"))
    p.add_argument("--only", nargs="+", help="numbers of the experiments to run, as 01 02 15")
    p.add_argument("--seeds", type=int, default=5, help="seeds of an ordinary setting")
    p.add_argument("--max-steps", type=int, default=1_000_000)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--qwen-rows", type=str, default=None,
                   help="an .npz with arrays digits and owl, for experiment 17")  # fmt: skip
    p.add_argument("--teacher-target", choices=("value", "change"), default="value",
                   help="value: the owl output is trained to equal beta . x; "
                        "change: it is trained to change by beta . x")  # fmt: skip
    p.add_argument("--slow", action="store_true",
                   help="also run digit rows correlated at 0.999 and above under two or more "
                        "hidden layers")  # fmt: skip
    p.add_argument("--summary", action="store_true", help="print the tables and run nothing")
    p.add_argument("--list", action="store_true", help="count the runs and run nothing")
    return p


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "results.jsonl"
    runs = plan(args.seeds, args.qwen_rows, args.teacher_target)
    if args.only:
        runs = [s for s in runs if s["experiment"].split()[0] in args.only]
    if not args.slow:
        left_out = sum(is_slow(s) for s in runs)
        runs = [s for s in runs if not is_slow(s)]
        print(f"{left_out} slow runs left out (add --slow to run them)", flush=True)
    done = {spec_key(r["spec"]) for r in load(results_path) if "error" not in r}
    todo = [s for s in runs if spec_key(s) not in done]
    groups = groups_of(todo)
    print(f"{len(runs)} runs, {len(runs) - len(todo)} already done, {len(todo)} to do "
          f"in {len(groups)} groups, {args.workers} at a time", flush=True)  # fmt: skip
    if args.list:
        return
    if todo and not args.summary:
        from multiprocessing import get_context

        began, finished = time.time(), 0
        jobs = [(g, args.max_steps, TOLERANCE) for g in groups]
        with get_context("spawn").Pool(args.workers) as pool, results_path.open("a") as out:
            for results in pool.imap_unordered(run_group, jobs):
                for r in results:
                    out.write(json.dumps(r) + "\n")
                    if "error" in r:
                        print(f"FAILED {r['spec']['experiment']}: {r['error']}", flush=True)
                out.flush()
                finished += len(results)
                print(f"{finished}/{len(todo)} runs, {(time.time() - began) / 60:.1f} minutes",
                      flush=True)  # fmt: skip
    wanted = {spec_key(s) for s in runs}
    text = summary([r for r in load(results_path) if spec_key(r["spec"]) in wanted])
    (args.out / "summary.txt").write_text(text)
    print(text)
    print(f"written: {results_path} and {args.out / 'summary.txt'}")


if __name__ == "__main__":
    sys.exit(main())
