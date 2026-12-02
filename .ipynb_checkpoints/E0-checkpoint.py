"""CPU E0 numerical diagnostics against the FederatedScope raw-gradient updater."""

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
import runpy
import sys
import tempfile

import numpy as np


P = np.array([0.5, 0.5])
Q_CASES = [(0.5, 0.5), (0.9, 0.1), (0.99, 0.01)]
METHODS = ("is", "pmc")
BETA1 = 0.9
EPSILON = 1e-8
UNIT = np.eye(2, dtype=np.float32)


def new_engine(updater, theta, q, method, args, beta2):
    return updater(theta, p=P.tolist(), q=list(q), probability="oracle",
                   method=method, lr=args.lr, beta1=BETA1, beta2=beta2,
                   epsilon=EPSILON)


def check_server(updater, args):
    """Verify the actual updater against the first step of Adam."""
    for q in Q_CASES:
        for client in (0, 1):
            a = P[client] / q[client]
            for method in METHODS:
                engine = new_engine(updater, np.zeros(2), q, method, args, .99)
                h = UNIT[client]
                result = engine.apply(client, 0, 0, h)
                if not result["accepted"] or engine.snapshot()[0] != 1:
                    raise AssertionError("The first update must be applied exactly once")
                np.testing.assert_allclose(result["weight"], a, rtol=1e-7)
                u = a * h.astype(np.float64)
                z = a * h.astype(np.float64)**2 if method == "pmc" else u**2
                np.testing.assert_allclose(engine.m, (1-BETA1)*u, rtol=2e-6)
                np.testing.assert_allclose(engine.v, .01*z, rtol=2e-6)
                np.testing.assert_allclose(engine.snapshot()[1],
                                           -args.lr*u/(np.sqrt(z)+EPSILON),
                                           rtol=2e-6)
                if engine.apply(client, 0, 0, h)["accepted"] or engine.snapshot()[0] != 1:
                    raise AssertionError("A duplicate advanced the version")

    # Optional input-level control: a one-step plain SGD delta encodes the raw gradient.
    theta = np.ones(2, dtype=np.float64)
    local_lr = .1
    delta = (theta - local_lr * UNIT[0]) - theta
    pseudo = (-delta / local_lr).astype(np.float32)
    np.testing.assert_array_equal(pseudo, UNIT[0])
    for method in METHODS:
        a, b = [new_engine(updater, theta, Q_CASES[1], method, args, .99)
                for _ in range(2)]
        a.apply(0, 0, 0, UNIT[0])
        b.apply(0, 0, 0, pseudo)
        for left, right in [(a.snapshot()[1], b.snapshot()[1]), (a.m, b.m), (a.v, b.v)]:
            np.testing.assert_array_equal(left, right)
    logging.info("PASS updater, duplicate rejection and one-step SGD delta parity")


def ema_hat(indicators, beta):
    """Bias-corrected zero-initialized EMA, computed in bounded FP64 blocks."""
    if beta == 0:
        return indicators.astype(np.float64)
    log_beta = np.log(beta)
    block = min(1024, max(1, int(35 / -log_beta)))
    powers = np.exp(log_beta * np.arange(block))[:, None]
    last = np.zeros(indicators.shape[1], dtype=np.float64)
    result = np.empty(indicators.shape, dtype=np.float64)
    for start in range(0, len(indicators), block):
        part = indicators[start:start+block]
        weights = powers[:len(part)]
        values = (1-beta) * weights * np.cumsum(part / weights, axis=0)
        values += beta * weights * last
        last = values[-1].copy()
        t = np.arange(start+1, start+len(part)+1)
        result[start:start+len(part)] = values / (-np.expm1(t * log_beta))[:, None]
    return result


def frozen_diagnostic(q, arrivals, args, moment_writer, ema_writer):
    q = np.asarray(q)
    freq = arrivals.mean(axis=0)
    a = P / q
    mu = freq * a
    standard_error = np.sqrt(q*(1-q)/len(arrivals))
    if np.any(np.abs(freq-q) > 6*standard_error + 2/len(arrivals)):
        raise AssertionError("Empirical arrivals deviate more than the sampling check permits")
    for method in METHODS:
        z_gain = a if method == "pmc" else a**2
        second = freq * z_gain
        expected = q * z_gain
        scale = mu / (np.sqrt(second) + EPSILON)
        for i in (0, 1):
            moment_writer.writerow([
                q[0], q[1], method, i, int(arrivals[:, i].sum()), freq[i],
                mu[i], P[i], second[i], P[i], expected[i], second[i]-P[i],
                (second[i]-P[i])/P[i], scale[i],
                P[i]/np.sqrt(expected[i]),
            ])
    smooth_first = ema_hat(arrivals, BETA1) * a
    for beta2 in args.beta2:
        smooth_arrival = ema_hat(arrivals, beta2)
        slow_beta = max(BETA1, beta2)
        requested = int(np.ceil(np.log(1e-4) / np.log(slow_beta)))
        burn_in = min(requested, len(arrivals)//2)
        for method in METHODS:
            z_gain = a if method == "pmc" else a**2
            m = smooth_first[burn_in:]
            v = smooth_arrival[burn_in:] * z_gain
            v_mean = v.mean(axis=0)
            scale = m / (np.sqrt(v) + EPSILON)
            for i in (0, 1):
                ema_writer.writerow([
                    q[0], q[1], method, i, beta2, burn_in, len(m),
                    m[:, i].mean(), v_mean[i], (v_mean[i]-P[i])/P[i],
                    v[:, i].std(), scale[:, i].mean(), scale[:, i].std(),
                    m[:, i].mean()/(np.sqrt(v_mean[i])+EPSILON),
                ])
    return (freq * len(arrivals)).round().astype(int).tolist()


def run_quadratic(updater, q, ids, method, beta2, args, writer):
    # Client i minimizes f_i(theta) = 0.5 * theta_i**2, with theta_0=(1, 1).
    engine = new_engine(updater, np.ones(2), q, method, args, beta2)
    sequence = [0, 0]
    trajectory = np.empty((len(ids)+1, 2), dtype=np.float32)
    trajectory[0] = engine.snapshot()[1]
    writer.writerow([q[0], q[1], method, beta2, 0, "", 1.0, 1.0, .5, "", ""])
    for t, client in enumerate(ids, start=1):
        i = int(client)
        h = UNIT[i] * trajectory[t-1, i]
        result = engine.apply(i, sequence[i], t-1, h)
        version, theta = engine.snapshot()
        if not result["accepted"] or version != t or result["staleness"] != 0:
            raise AssertionError(f"Unexpected result at quadratic step {t}: {result}")
        sequence[i] += 1
        trajectory[t] = theta
        loss = float(np.square(theta.astype(np.float64)).sum() / 4)
        writer.writerow([q[0], q[1], method, beta2, t, i, float(theta[0]),
                         float(theta[1]), loss, result["q_used"], result["weight"]])
    return trajectory


def plot_quadratic(path, curves, beta2):
    try:
        import matplotlib
    except ImportError:
        logging.info("Matplotlib unavailable. The numerical CSV files are complete.")
        return False
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, q in zip(axes, Q_CASES):
        for method, color in zip(METHODS, ["tab:blue", "tab:orange"]):
            curve = np.abs(curves[(q, method)])
            ax.plot(curve[:, 0], color=color, label=f"{method.upper()} A")
            ax.plot(curve[:, 1], color=color, linestyle="--", label=f"{method.upper()} B")
        ax.set(title=f"q={q}", xlabel="Accepted updates")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Absolute residual")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"E0 orthogonal quadratic, beta2={beta2}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/PMC_1"))
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--steps", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--beta2", type=float, nargs="+", default=[.9, .99, .999])
    parser.add_argument("--lr", type=float, default=.005)
    args = parser.parse_args()
    if args.samples < 2 or args.steps < 1 or args.seed < 0:
        parser.error("Expected samples >= 2, steps >= 1, and seed >= 0")
    if any(not 0 <= b < 1 for b in args.beta2) or len(set(args.beta2)) != len(args.beta2):
        parser.error("beta2 values must be unique and in [0,1)")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")

    root = args.root.resolve()
    source = root / "federatedscope" / "core" / "aggregators" / "pmc_aggregators.py"
    if not source.is_file():
        parser.error(f"Cannot find the FederatedScope updater: {source}")
    if args.output:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        parent = root / "exp"
        parent.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="e0_", dir=parent))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(output / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])

    result = {"passed": False, "updater": str(source),
              "updater_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "seed": args.seed, "samples_per_q": args.samples,
              "quadratic_steps_per_run": args.steps, "lr": args.lr, "beta1": BETA1,
              "beta2": args.beta2, "epsilon": EPSILON, "numpy": np.__version__,
              "cases": []}
    try:
        # Load only this project's updater. No FederatedScope trainer imports are needed.
        sys.dont_write_bytecode = True
        updater = runpy.run_path(str(source))["RawGradientAggregator"]
        check_server(updater, args)
        plt_beta = .99 if .99 in args.beta2 else args.beta2[0]
        curves = {}
        with (output / "fixed_moments.csv").open("w", newline="", encoding="utf-8") as fixed, \
             (output / "beta2_scan.csv").open("w", newline="", encoding="utf-8") as scan, \
             (output / "quadratic_trajectories.csv").open("w", newline="", encoding="utf-8") as quadratic:
            moment_writer, ema_writer, trajectory_writer = map(csv.writer, (fixed, scan, quadratic))
            moment_writer.writerow(["q_a", "q_b", "method", "coordinate", "count", "empirical_q",
                                    "empirical_mu", "target_mu", "empirical_second", "target_second",
                                    "expected_second_under_method", "second_error", "second_relative_error",
                                    "ratio_of_empirical_moments", "theoretical_ratio_without_epsilon"])
            ema_writer.writerow(["q_a", "q_b", "method", "coordinate", "beta2", "burn_in", "tail_steps",
                                 "mean_m_hat", "mean_v_hat", "v_hat_relative_error", "v_hat_std",
                                 "mean_step_scale", "step_scale_std", "ratio_of_mean_states"])
            trajectory_writer.writerow(["q_a", "q_b", "method", "beta2", "event", "client",
                                        "residual_a", "residual_b", "target_loss", "q_used", "weight"])
            for q in Q_CASES:
                ids = np.random.default_rng(args.seed).choice(2, args.samples, p=q)
                counts = frozen_diagnostic(q, ids[:, None] == np.arange(2), args,
                                           moment_writer, ema_writer)
                logging.info("PASS frozen moments and EMA scan q=%s counts=%s", q, counts)
                # Replay one paired stream across methods and beta2 for this q.
                quad_ids = np.random.default_rng(args.seed + 1).choice(2, args.steps, p=q)
                case = {"q": q, "frozen_counts": counts,
                        "quadratic_counts": np.bincount(quad_ids, minlength=2).tolist(),
                        "runs": []}
                for beta2 in args.beta2:
                    paired = []
                    for method in METHODS:
                        curve = run_quadratic(updater, q, quad_ids, method, beta2,
                                              args, trajectory_writer)
                        paired.append(curve)
                        final = curve[-1].astype(np.float64)
                        case["runs"].append({"method": method, "beta2": beta2,
                                             "final_residual": final.tolist(),
                                             "final_target_loss": float((final**2).sum()/4)})
                        if beta2 == plt_beta:
                            curves[(q, method)] = curve
                    if q == Q_CASES[0]:
                        np.testing.assert_array_equal(*paired)
                    logging.info("PASS quadratic q=%s beta2=%g for IS and PMC", q, beta2)
                result["cases"].append(case)
        result["plot_written"] = plot_quadratic(output / "quadratic_residuals.png", curves, plt_beta)
        result["passed"] = True
        logging.info("E0_PASSED %s", output)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        logging.exception("E0_FAILED %s", output)
        raise
    finally:
        (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
