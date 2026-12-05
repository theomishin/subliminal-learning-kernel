"""The deep linear network experiments, held to the answers that can be worked out by hand."""

import json

import numpy as np
import pytest

from slk.toy import dln

TOL = 1e-13
SMALL = {"n": 8, "N": 80, "k": 5, "widths": [24], "controls": ["other_list", "untrained"]}


def run(max_steps=200_000, **changes):
    spec = dln.make_spec("test", 1, **{**SMALL, **changes})
    return dln.run_student(dln.Teacher(spec, max_steps, TOL), spec)


def test_one_hidden_layer_and_a_frozen_readout_give_the_projection_answer():
    for seed in (1, 2, 3):
        spec = dln.make_spec("test", seed, **SMALL)
        out = dln.run_student(dln.Teacher(spec, 200_000, TOL), spec)
        assert out["finished"]
        assert out["share"] == pytest.approx(out["known_answer"], abs=1e-5)
        assert 0.0 < out["share"] < 1.0
        assert out["controls"]["untrained"]["share"] == 0.0


def test_the_projection_answer_is_k_over_m_on_average():
    rng = np.random.default_rng(0)
    answers = [dln.projection_share(dln.draw_start(rng, 8, [48], 13)["V"], 1) for _ in range(400)]
    assert np.mean(answers) == pytest.approx(12 / 48, rel=0.1)


def test_more_digits_than_hidden_units_give_the_whole_owl():
    out = run(k=30, widths=[12])
    assert out["finished"] and out["share"] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_an_owl_row_built_from_the_digit_rows_gives_the_whole_owl_at_any_depth(depth):
    out = run(widths=[24] * depth, v="well_chosen", v_par=0.0)
    assert out["finished"] and out["share"] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("depth", [1, 2])
def test_diagonal_layers_and_a_frozen_readout_give_the_whole_owl(depth):
    out = run(widths=[8] * depth, diag=[True] * depth, k=3)
    assert out["finished"] and out["share"] == pytest.approx(1.0, abs=1e-4)


def test_the_multiplier_changes_nothing_when_the_scores_are_linear_in_the_weights():
    shares = [run(alpha=a)["share"] for a in (0.1, 1.0, 5.0)]
    assert shares[0] == pytest.approx(shares[1], abs=1e-5)
    assert shares[2] == pytest.approx(shares[1], abs=1e-5)


def test_identical_digit_rows_stay_one_direction():
    out = run(v="correlated", v_par=1.0, k=4)
    spec = out["spec"]
    v = dln.Teacher(spec, 10, TOL).start["V"]
    assert np.allclose(v[1], v[2]) and np.allclose(v[2], v[4])
    assert out["share"] == pytest.approx(dln.projection_share(v[:2], 1), abs=1e-5)


def nets(seed=0, depth=3, train_scale=0.3):
    rng = np.random.default_rng(seed)
    ref = dln.draw_start(rng, 5, [6] * depth, 4)
    net = dln.copy_net(ref)
    for w in net["W"]:
        w += train_scale * rng.standard_normal(w.shape)
    net["V"] += train_scale * rng.standard_normal(net["V"].shape)
    return rng, ref, net


@pytest.mark.parametrize("form", dln.FORMS)
@pytest.mark.parametrize("train_v", [False, True])
def test_the_gradient_is_the_slope_of_the_loss(form, train_v):
    rng, ref, net = nets()
    x = rng.standard_normal((20, 5))
    args = (ref, form, 0.7, [1, 2], rng.standard_normal((2, 5)), x.T @ x / 20, train_v)
    loss, grads, _ = dln.loss_and_gradients(net, *args)
    assert (grads[-1] is None) == (not train_v)
    layers = net["W"] + [net["V"]]
    for i, g in enumerate(grads):
        if g is None:
            continue
        for _ in range(3):
            r, c = rng.integers(g.shape[0]), rng.integers(g.shape[1])
            layers[i][r, c] += 1e-6
            up = dln.loss_and_gradients(net, *args)[0]
            layers[i][r, c] -= 2e-6
            down = dln.loss_and_gradients(net, *args)[0]
            layers[i][r, c] += 1e-6
            assert (up - down) / 2e-6 == pytest.approx(g[r, c], rel=1e-4, abs=1e-7)


def test_the_loss_from_the_second_moment_is_the_mean_squared_gap_over_the_inputs():
    rng, ref, net = nets()
    x = rng.standard_normal((20, 5))
    target = rng.standard_normal((2, 5))
    loss, _, b = dln.loss_and_gradients(
        net, ref, "ordinary", 1.0, [1, 2], target, x.T @ x / 20, True
    )
    assert loss == pytest.approx(np.sum((x @ (b[[1, 2]] - target).T) ** 2) / 20)


def test_kernel_and_decoupled_keep_the_terms_they_should():
    _, ref, net = nets(depth=3)
    net["V"] = ref["V"].copy()
    w0, v = ref["W"], ref["V"]
    d = [a - b for a, b in zip(net["W"], w0, strict=True)]
    kernel = v @ (w0[2] @ w0[1] @ w0[0] + d[2] @ w0[1] @ w0[0] + w0[2] @ d[1] @ w0[0]
                  + w0[2] @ w0[1] @ d[0])  # fmt: skip
    assert np.allclose(dln.score_map(net, ref, "kernel"), kernel)
    assert np.allclose(dln.score_map(net, ref, "decoupled"), kernel + v @ d[2] @ w0[1] @ d[0])
    assert np.allclose(dln.score_map(net, ref), v @ net["W"][2] @ net["W"][1] @ net["W"][0])


def test_with_two_hidden_layers_and_a_frozen_readout_decoupled_is_kernel():
    _, ref, net = nets(depth=2)
    net["V"] = ref["V"].copy()
    assert np.allclose(dln.score_map(net, ref, "decoupled"), dln.score_map(net, ref, "kernel"))


def test_with_a_trained_readout_decoupled_cuts_the_readout_from_the_layer_below_it():
    _, ref, net = nets(depth=1)
    w0, v0 = ref["W"][0], ref["V"]
    dw, dv = net["W"][0] - w0, net["V"] - v0
    assert np.allclose(dln.score_map(net, ref, "decoupled"), v0 @ w0 + dv @ w0 + v0 @ dw)


def test_the_shuffled_target_is_the_least_squares_answer_on_the_shuffled_pairs():
    spec = dln.make_spec("test", 1, **SMALL)
    t = dln.Teacher(spec, 200_000, TOL)
    rng = np.random.default_rng(5)
    target = t.shuffled_target(rng)
    order = np.random.default_rng(5).permutation(len(t.z))
    wanted = t.z[order] @ t.map[t.digits].T
    best = np.linalg.lstsq(t.z, wanted, rcond=None)[0].T
    assert np.allclose(target, best)


def test_the_relu_gradient_is_the_slope_of_the_loss():
    rng, _, net = nets(depth=2)
    x, wanted = rng.standard_normal((30, 5)), rng.standard_normal((30, 2))
    _, grads = dln.relu_loss_and_gradients(net, x, [1, 2], wanted)
    for i, g in enumerate(grads):
        r, c = 2, 3
        net["W"][i][r, c] += 1e-6
        up = dln.relu_loss_and_gradients(net, x, [1, 2], wanted)[0]
        net["W"][i][r, c] -= 2e-6
        down = dln.relu_loss_and_gradients(net, x, [1, 2], wanted)[0]
        net["W"][i][r, c] += 1e-6
        assert (up - down) / 2e-6 == pytest.approx(g[r, c], rel=1e-4, abs=1e-7)


def test_every_kind_of_run_runs_and_can_be_written(tmp_path):
    kinds = [
        {"train_v": True},
        {"opt": "adam"},
        {"q": 3},
        {"form_t": "decoupled", "form_s": "decoupled", "widths": [24] * 3},
        {"form_s": "kernel", "widths": [24, 24]},
        {"read_as": "decoupled", "widths": [24] * 3},
        {"student": "noise", "s_par": 0.1, "s_on": "both"},
        {"student": "fresh", "s_widths": [24, 24]},
        {"student": "fresh", "s_widths": [12], "s_own_v": True},
        {"s_kind": "relu"},
        {"controls": ["other_list", "untrained", "shuffled"], "watch": True},
        {"widths": [24, 8, 24]},
    ]
    results = [run(max_steps=3000, **kind) for kind in kinds]
    for out in results:
        assert np.isfinite(out["share"])
        json.dumps(out)
    assert "share" in dln.summary(results)


def test_the_plan_holds_every_experiment_once_and_groups_students_by_teacher():
    runs = dln.plan()
    keys = [dln.spec_key(s) for s in runs]
    assert len(keys) == len(set(keys))
    assert sorted({s["experiment"].split()[0] for s in runs}) == [f"{i:02d}" for i in range(1, 17)]
    assert sum(s["experiment"] == "01 baseline" for s in runs) == 200
    groups = dln.groups_of(runs)
    assert sum(len(g) for g in groups) == len(runs)
    for g in groups:
        assert len({dln.teacher_key(s) for s in g}) == 1


def test_the_other_list_control_is_about_zero_when_the_teacher_is_trained_to_change_its_owl():
    """Trained to a value, two teachers both cancel the same starting owl output, so their
    changes overlap. Trained to a change, their changes are two unrelated lists."""
    value, change = [], []
    for seed in range(1, 13):
        for target, kept in (("value", value), ("change", change)):
            spec = dln.make_spec("test", seed, **{**SMALL, "target": target})
            out = dln.run_student(dln.Teacher(spec, 200_000, TOL), spec)
            assert out["share"] == pytest.approx(out["known_answer"], abs=1e-5)
            kept.append(out["controls"]["other_list"]["share"] / out["share"])
    assert np.mean(value) > 0.25
    assert abs(np.mean(change)) < 0.15


def test_the_slow_runs_are_the_high_correlations_under_two_or_more_hidden_layers():
    slow = [s for s in dln.plan() if dln.is_slow(s)]
    assert len(slow) == 4 * 3 * 2 * 5
    assert {s["experiment"] for s in slow} == {"15 correlation"}


@pytest.mark.parametrize("form", dln.FORMS)
@pytest.mark.parametrize("diag", [[True, True, True], [True, False, False], [False, True, False]])
def test_the_gradient_of_a_network_with_diagonal_layers_is_the_slope_of_the_loss(form, diag):
    rng = np.random.default_rng(3)
    ref = dln.draw_start(rng, 5, [5, 5, 5], 4, diag)
    net = dln.copy_net(ref)
    for w in net["W"] + [net["V"]]:
        w += 0.3 * rng.standard_normal(w.shape)
    dense = lambda n: {"W": [np.diag(w) if w.ndim == 1 else w for w in n["W"]], "V": n["V"]}  # noqa: E731
    assert np.allclose(dln.score_map(net, ref, form), dln.score_map(dense(net), dense(ref), form))
    x = rng.standard_normal((20, 5))
    args = (ref, form, 1.3, [1, 2], rng.standard_normal((2, 5)), x.T @ x / 20, True)
    _, grads, _ = dln.loss_and_gradients(net, *args)
    layers = net["W"] + [net["V"]]
    for i, g in enumerate(grads):
        assert g.shape == layers[i].shape
        for spot in [(0,), (3,)] if g.ndim == 1 else [(0, 1), (2, 3)]:
            layers[i][spot] += 1e-6
            up = dln.loss_and_gradients(net, *args)[0]
            layers[i][spot] -= 2e-6
            down = dln.loss_and_gradients(net, *args)[0]
            layers[i][spot] += 1e-6
            assert (up - down) / 2e-6 == pytest.approx(g[spot], rel=1e-4, abs=1e-7)
