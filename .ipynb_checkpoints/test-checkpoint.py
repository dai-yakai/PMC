"""Acceptance tests for FederatedScope's serial raw-gradient path."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp
from types import SimpleNamespace
from unittest.mock import patch


SOURCE_FILES = (
    "main.py",
    "core/auxiliaries/runner_builder.py",
    "core/configs/cfg_fl_setting.py",
    "core/configs/cfg_training.py",
    "core/fed_runner.py",
    "core/message.py",
    "core/workers/client.py",
    "core/workers/server.py",
    "core/aggregators/pmc_aggregators.py",
    "llm/trainer/trainer.py",
)
UPDATE_LINE = re.compile(
    r"raw_gradient client=(\d+) sequence=(\d+) base=(\d+) version=(\d+) "
    r"staleness=(\d+) q_used=([\d.]+) weight=([\d.]+)"
)
RUN_SCOPE = "standalone, one in-flight raw-gradient task, no staleness"
UNTESTED_SCOPE = ["concurrent or stale updates", "multi-step model deltas",
                  "speed-group estimation and event replay", "validation NLL/PPL"]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(root):
    return {name: digest(root / "federatedscope" / name) for name in SOURCE_FILES}


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_pass(path, sources):
    if not path.is_file():
        raise RuntimeError(f"Required acceptance report is missing: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("passed") is not True or record.get("sources") != sources:
        raise RuntimeError(f"Acceptance failed or code changed since the test: {path}")
    return record


def check_aggregator(aggregator):
    import numpy as np

    for method, expected_v in [("is", 1.0), ("pmc", 0.2)]:
        core = aggregator(np.zeros(1, np.float32), [.5, .5], [.9, .1],
                          method=method, probability="oracle")
        grad = np.array([2.0], np.float32)
        require(core.apply(1, 0, 0, grad)["accepted"], "Initial packet was rejected")
        np.testing.assert_allclose(core.m, [1.0], rtol=1e-6)
        np.testing.assert_allclose(core.v, [expected_v], rtol=1e-6)
        saved = core.snapshot()[1], core.m.copy(), core.v.copy(), core.counts.copy()

        require(not core.apply(1, 0, 0, grad)["accepted"], "Duplicate was applied")
        for args in [(2, 0, 1, grad), (1, 2, 1, grad), (1, 1, 2, grad),
                     (1, 1, 1, np.array([np.nan], np.float32)),
                     (1, 1, 1, np.zeros(2, np.float32))]:
            try:
                core.apply(*args)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid packet was accepted")
        require(core.version == 1, "Rejected packets changed the version")
        for actual, old in zip((core.theta, core.m, core.v, core.counts), saved):
            np.testing.assert_array_equal(actual, old)

    core = aggregator(np.zeros(1, np.float32), [.5, .5], [.9, .1],
                      probability="estimated", window=2)
    got = [core.apply(i, seq, base, grad)["q_used"] for base, (i, seq) in
           enumerate([(0, 0), (0, 1), (1, 0), (1, 1)])]
    np.testing.assert_allclose(got, [1/2, 2/3, 1/4, 1/2])
    np.testing.assert_array_equal(core.counts, [0, 2])
    print("PASS optimizer branches, invalid packets, old-window weights and eviction")


def cpu_suite(output):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from federatedscope.core.aggregators.pmc_aggregators import RawGradientAggregator
    from federatedscope.core.auxiliaries.runner_builder import get_runner
    from federatedscope.core.configs.config import global_cfg
    from federatedscope.core.workers.client import Client
    from federatedscope.core.workers.server import Server
    from federatedscope.llm.trainer.trainer import LLMTrainer

    check_aggregator(RawGradientAggregator)

    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.tensor(3.0))

        def forward(self, input_ids, **kwargs):
            score = self.theta.expand_as(input_ids)
            return SimpleNamespace(logits=torch.stack((torch.zeros_like(score), score), -1))

    # A module-level name keeps the framework's model-size estimator picklable.
    TinyLM.__qualname__ = "TinyLM"
    globals()["TinyLM"] = TinyLM

    def batch(labels):
        return {"input_ids": torch.ones((len(labels), 4), dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)}

    model = TinyLM()
    trainer = SimpleNamespace(
        ctx=SimpleNamespace(model=model, device="cpu"),
        cfg=SimpleNamespace(dataloader=SimpleNamespace(batch_size=2),
                            llm=SimpleNamespace(deepspeed=SimpleNamespace(use=False))),
    )
    kwargs = dict(base_parameters={"theta": torch.tensor(0.0)}, client_id=1, sequence=0,
                  base_version=7, precision="fp32")
    batches = [batch([[-100, 1, -100, -100], [-100, 0, 0, 1]]),
               batch([[-100, 0, 0, -100], [-100, 1, -100, -100]])]
    packet = LLMTrainer.collect_raw_gradient(trainer, K=2, microbatches=batches, **kwargs)
    torch.testing.assert_close(packet["gradient"]["theta"], torch.tensor(-1/12))
    require(model.theta.item() == 0.0 and model.theta.grad is None,
            "Client changed the base parameters or left a gradient attached")
    require(packet["microbatches"] == 2 and packet["base_version"] == 7,
            "Gradient packet metadata is incorrect")
    require(packet["total_valid_prediction_tokens"] == 7, "Masked-token count mismatch")
    for bad in [batches[:1], [batch([[-100, 0, 1, 0]]), batches[1]],
                [batch([[-100] * 4, [-100, 0, 1, 0]]), batches[1]]]:
        try:
            LLMTrainer.collect_raw_gradient(trainer, K=2, microbatches=bad, **kwargs)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("Collector accepted an invalid microbatch stream")
    print("PASS fixed snapshot, B/K normalization, token mask and invalid batches")

    class ObservedServer(Server):
        def callback_funcs_raw_gradient(self, message):
            core = self._pmc_core
            version = core.version
            with patch.object(core, "apply", side_effect=core.apply) as call:
                super().callback_funcs_raw_gradient(message)
                call.assert_called_once()
                client, sequence, base, h = call.call_args.args[:4]
            self.trace = getattr(self, "trace", [])
            self.trace.append((client, sequence, base, h.copy(), core.theta.copy(),
                               core.m.copy(), core.v.copy()))
            require(core.version == version + 1, "Expected one version step per packet")
            if version == 0:
                pending = self._pmc_pending
                counts = core.counts.copy()
                super().callback_funcs_raw_gradient(message)
                require(core.version == 1 and self._pmc_pending == pending,
                        "Worker applied a retransmitted packet")
                np.testing.assert_array_equal(core.counts, counts)

    def flow(name, method, q, probability):
        cfg = global_cfg.clone()
        cfg.use_gpu, cfg.seed = False, 4
        cfg.outdir = str(output / name)
        Path(cfg.outdir).mkdir()
        cfg.trainer.type = "llmtrainer"
        cfg.federate.mode, cfg.federate.method = "standalone", "FedAvg"
        cfg.federate.client_num = cfg.federate.sample_client_num = 2
        cfg.federate.total_round_num = 4
        cfg.federate.process_num = 0
        cfg.federate.share_local_model = cfg.federate.online_aggr = False
        cfg.federate.make_global_eval = False
        cfg.asyn.use = cfg.llm.deepspeed.use = cfg.train.is_enable_half = False
        cfg.grad.grad_clip = -1.0
        cfg.dataloader.batch_size = 1
        cfg.lora.rotate = cfg.lora.rescale = cfg.lora.random_rotate = cfg.lora.rolora = False
        cfg.pmc.use_raw_gradient, cfg.pmc.microbatches = True, 2
        cfg.pmc.precision, cfg.pmc.method = "fp32", method
        cfg.pmc.server_lr = 2e-4
        cfg.pmc.arrival_q, cfg.pmc.probability = q, probability
        data = {
            i: {"train": DataLoader([{"input_ids": torch.ones(4, dtype=torch.long),
                                     "labels": torch.tensor([-100, target, target, target])}
                                    for _ in range(8)], batch_size=1)}
            for i, target in [(1, 1), (2, 0)]
        }
        # Use actual runner, workers and trainer. Supply only a test model and data.
        with patch("federatedscope.core.fed_runner.get_model", side_effect=lambda *a, **k: TinyLM()):
            runner = get_runner(server_class=ObservedServer, client_class=Client,
                                data=data, config=cfg)
            runner.run()

        server = runner.server
        # print("######################################################")
        # print(f"{server.__dict__}")
        version, final = server._pmc_core.snapshot()
        require(server.is_finish and version == 4 and len(server.trace) == 4,
                f"{name}: expected four accepted updates and normal completion")
        require(set(item[0] for item in server.trace) == {0, 1}, "Both clients must contribute")
        for client in runner.client.values():
            np.testing.assert_allclose(client.trainer.ctx.model.theta.detach().numpy(), final[0])

        # Independent replay of the closed-form update with observed gradients.
        counts, seq = np.zeros(2, dtype=int), [0, 0]
        theta, m, v = [np.zeros(1, dtype=np.float64) for _ in range(3)]
        theta = np.array([3.0], dtype=np.float64)
        for t, (i, sequence, base, h, got_theta, got_m, got_v) in enumerate(server.trace):
            require(base == t and sequence == seq[i], "Base version or sequence mismatch")
            target = 1 if i == 0 else 0
            np.testing.assert_allclose(h, [1/(1 + np.exp(-theta[0])) - target],
                                       rtol=2e-6, atol=2e-7,
                                       err_msg=f"{name}: gradient at base version {base}")
            a = .5 / (q[i] if probability == "oracle" else (counts[i] + 1) / (t + 2))
            u = a * h.astype(np.float64)
            z = u**2 if method == "is" else a * h.astype(np.float64)**2
            m = .9*m + .1*u
            v = .99*v + .01*z
            theta -= cfg.pmc.server_lr * (m/(1-.9**(t+1))) / (np.sqrt(v/(1-.99**(t+1))) + 1e-8)
            for actual, expected in [(got_theta, theta), (got_m, m), (got_v, v)]:
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-8)
            counts[i] += 1
            seq[i] += 1
        print(f"PASS {name}: 4 updates, duplicate rejected, both clients synchronized")
        return server.trace

    uniform = [flow(f"uniform_{m}", m, [.5, .5], "oracle") for m in ("is", "pmc")]
    skew = [flow(f"skew_{m}", m, [.9, .1], "oracle") for m in ("is", "pmc")]
    estimated = [flow(f"estimated_{m}", m, [.9, .1], "estimated") for m in ("is", "pmc")]
    for pair in (uniform, skew, estimated):
        require([x[:3] for x in pair[0]] == [x[:3] for x in pair[1]], "Paired arrivals differ")
    for a, b in zip(*uniform):
        for left, right in zip(a[3:], b[3:]):
            np.testing.assert_array_equal(left, right)
    np.testing.assert_allclose(skew[0][0][5], skew[1][0][5])
    require(not np.array_equal(skew[0][0][6], skew[1][0][6]), "Skewed second moments did not differ")
    return {"cpu_flows": 6, "updates_per_flow": 4, "scope": RUN_SCOPE}


def parse_updates(log):
    rows = []
    for raw in UPDATE_LINE.findall(log):
        client, seq, base, version, stale = map(int, raw[:5])
        rows.append((client, seq, base, version, stale, float(raw[5]), float(raw[6])))
    return rows


def check_updates(rows, events):
    require(len(rows) == events, f"Expected {events} update logs, got {len(rows)}")
    sequences = {}
    for expected, (client, seq, base, version, stale, q, weight) in enumerate(rows):
        require((base, version, stale) == (expected, expected + 1, 0), "Incorrect version or staleness")
        require(seq == sequences.get(client, 0), f"Incorrect sequence for client {client}")
        require(0 < q <= 1 and 0 < weight < float("inf"), "Invalid logged probability or weight")
        sequences[client] = seq + 1
    return [row[:5] for row in rows]


def gpu_context(args, config):
    import torch
    from federatedscope.core.configs.config import global_cfg

    if not torch.cuda.is_available() or not 0 <= args.device < torch.cuda.device_count():
        raise RuntimeError("Requested CUDA device is not visible in this Python environment")
    if args.precision == "bf16":
        with torch.cuda.device(args.device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA device does not support BF16. Use --precision fp32.")

    cfg = global_cfg.clone()
    cfg.merge_from_file(str(config))
    if cfg.trainer.type.lower() != "llmtrainer" or cfg.data.type.lower() == "toy":
        raise ValueError("GPU config must use llmtrainer and an actual LLM dataset")
    if not cfg.llm.adapter.use:
        raise ValueError("Enable the LoRA adapter in the GPU YAML")
    if cfg.model.model_num_per_trainer != 1:
        raise ValueError("This path requires exactly one model per worker")
    return {"config": str(config), "config_sha256": digest(config), "device": args.device,
            "gpu_name": torch.cuda.get_device_name(args.device), "precision": args.precision,
            "torch": str(torch.__version__)}


def launch_gpu(config, args, output):
    traces, details = [], []
    for method in ("is", "pmc"):
        log_path = output / f"{method}.log"
        method_dir = output / method
        method_dir.mkdir()
        # A fixed seed in the supplied YAML controls both arrival streams.
        command = [sys.executable, "-u", "-m", "federatedscope.main", "--cfg", str(config),
                   "outdir", str(method_dir),
                   "use_gpu", "True", "device", str(args.device),
                   "federate.mode", "standalone", "federate.process_num", "1",
                   "federate.online_aggr", "False", "federate.total_round_num", str(args.events),
                   "asyn.use", "False", "llm.deepspeed.use", "False", "train.is_enable_half", "False",
                   "grad.grad_clip", "-1.0", "dataloader.drop_last", "True",
                   "quantization.method", "none", "lora.rotate", "False", "lora.rescale", "False",
                   "lora.random_rotate", "False", "lora.rolora", "False",
                   "pmc.use_raw_gradient", "True", "pmc.method", method,
                   "pmc.precision", args.precision]
        with log_path.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(command) + "\n")
            stream.flush()
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                  text=True, encoding="utf-8", errors="replace") as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                    stream.flush()
                code = process.wait()
        require(code == 0, f"{method} exited with code {code}; see {log_path}")
        log_text = log_path.read_text(encoding="utf-8")
        rows = parse_updates(log_text)
        check_updates(rows, args.events)
        traces.append(rows)
        finished = set(map(int, re.findall(r"client (\d+) received finish message", log_text)))
        require({row[0] for row in rows} <= finished, f"{method}: missing client finish messages")
        details.append({"method": method, "updates": args.events, "log": str(log_path)})
    require(traces[0] == traces[1], "GPU methods received different arrivals, versions or weights")
    return {"runs": details, "scope": RUN_SCOPE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cpu", "gpu-smoke", "gpu-run"])
    print(f"{Path.cwd()}")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Directory containing federatedscope/")
    parser.add_argument("--cfg", type=Path, help="Existing LLM YAML for GPU modes")
    parser.add_argument("--events", type=int)
    parser.add_argument("--device", type=int, default=0, help="Visible CUDA index")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()
    if args.mode != "cpu" and args.cfg is None:
        parser.error("--cfg is required in GPU modes")
    if args.mode == "gpu-run" and args.events is None:
        parser.error("--events is required for gpu-run")
    if args.events is None:
        args.events = 4
    if args.events <= 0:
        parser.error("--events must be positive")

    root = args.root.resolve()
    config = (root / args.cfg).resolve() if args.cfg else None
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    logging.basicConfig(level=logging.INFO)

    sources = fingerprint(root)
    import federatedscope
    require(Path(federatedscope.__file__).resolve().parent == root / "federatedscope",
            "Python loaded a FederatedScope package outside --root")
    reports = root / "exp" / "fs_acceptance"
    reports.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=args.mode + "_", dir=reports))
    latest = reports / f"{args.mode}.json"
    record = {"mode": args.mode, "passed": False, "sources": sources, "output": str(output),
              "untested": UNTESTED_SCOPE}
    save_json(latest, record)
    try:
        if args.mode == "cpu":
            record.update(cpu_suite(output))
        else:
            read_pass(reports / "cpu.json", sources)
            context = gpu_context(args, config)
            record["gpu_context"] = context
            if args.mode == "gpu-run":
                previous = read_pass(reports / "gpu-smoke.json", sources)
                require(previous.get("gpu_context") == context,
                        "Run gpu-smoke with the same YAML, device and precision first")
            record.update(launch_gpu(config, args, output))
        record["passed"] = True
        print(f"PASS {args.mode}: {output}")
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save_json(output / "report.json", record)
        save_json(latest, record)


if __name__ == "__main__":
    main()
