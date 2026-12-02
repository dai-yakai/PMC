def collect_raw_gradient(
        self,
        base_parameters,
        K,
        *,
        client_id,
        sequence,
        base_version,
        precision="bf16",
        seed=None,
        microbatches=None,
        expected_layout_hash=None,
        verify_parameters=True,
):
    """
    在同一基础参数版本上计算 K 个微批次的平均原始梯度。

    参数
    ----
    base_parameters:
        服务器下发的可训练参数字典。

        对当前 AdapterModel，应直接使用其 state_dict() 默认返回的
        可训练参数名称，不要自行添加外层 "model." 前缀。

        要求名称集合与本地 requires_grad=True 的参数集合完全一致。

    K:
        微批次数。每个微批次的平均损失梯度等权平均。

    client_id:
        客户端编号。

    sequence:
        该客户端的任务序列号，由调用者管理。

    base_version:
        基础参数版本，由服务器下发。
        不要未经检查直接用通信轮次代替参数更新版本。

    precision:
        "bf16":
            冻结权重使用 BF16，可训练参数和梯度累加器使用 FP32。
            仅支持 CUDA。
        "fp32":
            模型参数及计算使用 FP32，支持 CPU/CUDA。

    seed:
        本任务的 PyTorch 随机种子。
        None 时根据实验种子、客户端编号、序列号和基础版本生成。

    microbatches:
        可选的微批次 iterable，每个元素为包含以下字段的字典：
            input_ids, labels, attention_mask（可选）

        指定后消费其中的前 K 个批次；不足 K 个直接报错。
        不指定时，使用客户端训练 DataLoader，并维护独立迭代器。

    expected_layout_hash:
        可选。服务器期望的参数布局哈希，不一致时拒绝计算。

    verify_parameters:
        是否在结束时检查可训练参数与基础参数逐项相同。

    返回
    ----
    packet:
        包含客户端编号、序列号、基础版本、参数布局和
        CPU FP32 原始平均梯度的字典。

    注意
    ----
    1. 调用期间必须独占该模型；不能与其他客户端更新并发。
    2. 不调用 trainer.train()，不调用任何 optimizer.step()。
    3. 不更新客户端序列号，不发送网络消息。
    4. 失败时抛出异常，不返回部分梯度。
    5. 不支持 DeepSpeed、DDP、DataParallel、量化或多卡切分模型。
    """
    import hashlib
    import json
    import numbers
    import time
    from collections import OrderedDict
    from collections.abc import Mapping

    import torch
    from torch.utils.data import Dataset

    from federatedscope.core.auxiliaries.ReIterator import ReIterator
    from federatedscope.core.auxiliaries.dataloader_builder import (
        get_dataloader,
    )
    from federatedscope.core.data.wrap_dataset import WrapDataset
    from federatedscope.llm.model.adapter_builder import AdapterModel

    # ---------- 1. 参数和模式检查 ----------
    for field_name, value in (
            ("K", K),
            ("client_id", client_id),
            ("sequence", sequence),
            ("base_version", base_version),
    ):
        if isinstance(value, bool) or not isinstance(
                value, numbers.Integral
        ):
            raise TypeError(f"{field_name} 必须是整数")

    K = int(K)
    client_id = int(client_id)
    sequence = int(sequence)
    base_version = int(base_version)

    if K <= 0:
        raise ValueError("K 必须大于 0")
    if min(client_id, sequence, base_version) < 0:
        raise ValueError("编号、序列号和基础版本不能为负数")

    if precision not in ("bf16", "fp32"):
        raise ValueError("precision 只能是 'bf16' 或 'fp32'")

    if not isinstance(base_parameters, Mapping) or not base_parameters:
        raise ValueError("base_parameters 必须是非空参数字典")

    if self.cfg.llm.deepspeed.use:
        raise RuntimeError(
            "原始梯度采集路径要求 llm.deepspeed.use=False"
        )

    if self.cfg.train.is_enable_half:
        raise RuntimeError(
            "请设置 train.is_enable_half=False；"
            "本函数自行管理冻结权重和可训练参数的精度"
        )

    if self.cfg.grad.grad_clip > 0:
        raise RuntimeError(
            "请设置 grad.grad_clip=-1.0，关闭额外梯度裁剪"
        )

    for option in ("rotate", "rescale", "random_rotate", "rolora"):
        if getattr(self.cfg.lora, option, False):
            raise RuntimeError(
                f"机理实验要求 lora.{option}=False"
            )

    if torch.is_inference_mode_enabled():
        raise RuntimeError(
            "不能在 torch.inference_mode() 中采集梯度"
        )

    model = self.ctx.model

    if isinstance(
            model,
            (
                    torch.nn.DataParallel,
                    torch.nn.parallel.DistributedDataParallel,
            ),
    ):
        raise RuntimeError("此实现仅支持未包装 DDP/DP 的单卡模型")

    # AdapterModel.state_dict() 使用内部模型的参数名称。
    # 因此这里也从内部模型取得 named_parameters()，保持名称一致。
    parameter_model = (
        model.model if isinstance(model, AdapterModel) else model
    )

    if (
            getattr(parameter_model, "is_loaded_in_4bit", False)
            or getattr(parameter_model, "is_loaded_in_8bit", False)
    ):
        raise RuntimeError("此实现不支持 4bit/8bit 量化模型")

    device_map = getattr(parameter_model, "hf_device_map", None)
    if device_map and len(
            {str(value) for value in device_map.values()}
    ) > 1:
        raise RuntimeError("此实现不支持多设备切分或 CPU offload")

    device_spec = self.ctx.device
    if isinstance(device_spec, numbers.Integral):
        device = torch.device(f"cuda:{int(device_spec)}")
    else:
        device = torch.device(device_spec)

    if device.type not in ("cpu", "cuda"):
        raise RuntimeError("此实现仅支持 CPU 或 CUDA")

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用")
        if device.index is None:
            device = torch.device(
                "cuda", torch.cuda.current_device()
            )

    use_amp = precision == "bf16"

    if use_amp:
        if device.type != "cuda":
            raise RuntimeError(
                "CPU 请使用 precision='fp32'"
            )
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("当前 GPU 不支持 BF16")

    # ---------- 2. 对齐参数布局与基础快照 ----------
    initial_named = OrderedDict(
        sorted(
            (name, p)
            for name, p in parameter_model.named_parameters()
            if p.requires_grad
        )
    )

    if not initial_named:
        raise RuntimeError("模型没有可训练参数")

    local_names = set(initial_named)
    base_names = set(base_parameters)

    if local_names != base_names:
        missing = sorted(local_names - base_names)
        unexpected = sorted(base_names - local_names)
        raise ValueError(
            "服务器与客户端参数名称不一致。"
            f" 缺少={missing[:8]}，额外={unexpected[:8]}"
        )

    base_cpu = OrderedDict()
    layout = []

    for name, p in initial_named.items():
        value = torch.as_tensor(base_parameters[name]).detach()

        if not value.is_floating_point():
            raise TypeError(f"基础参数不是浮点张量：{name}")

        value = value.to(
            device="cpu", dtype=torch.float32
        ).contiguous().clone()

        if tuple(value.shape) != tuple(p.shape):
            raise ValueError(f"基础参数形状不一致：{name}")
        if not torch.isfinite(value).all().item():
            raise FloatingPointError(
                f"基础参数存在非有限值：{name}"
            )

        base_cpu[name] = value
        layout.append(
            {
                "name": name,
                "shape": list(p.shape),
                "numel": p.numel(),
                "dtype": "float32",
            }
        )

    layout_json = json.dumps(
        layout,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    layout_hash = hashlib.sha256(
        layout_json.encode("utf-8")
    ).hexdigest()

    if (
            expected_layout_hash is not None
            and layout_hash != expected_layout_hash
    ):
        raise ValueError("参数布局哈希与服务器不一致")

    # 指纹覆盖实际使用的 FP32 可训练参数。
    fingerprint = hashlib.sha256()
    fingerprint.update(layout_json.encode("utf-8"))
    for value in base_cpu.values():
        fingerprint.update(value.numpy().tobytes())
    base_fingerprint = fingerprint.hexdigest()

    # ---------- 3. 精度准备并加载基础参数 ----------
    # 清除可能由之前任务留下的梯度。
    model.zero_grad(set_to_none=True)

    frozen_dtype = (
        torch.bfloat16 if use_amp else torch.float32
    )

    # 在移动到 GPU 之前处理权重精度，避免先搬运整个 FP32 主干。
    # 不改变 requires_grad 标记。
    with torch.no_grad():
        for p in parameter_model.parameters():
            target_dtype = (
                torch.float32 if p.requires_grad else frozen_dtype
            )
            if p.is_floating_point() and p.dtype != target_dtype:
                p.data = p.data.to(dtype=target_dtype)

    model.to(device)

    # 移动设备后重新取得参数引用。
    parameters = OrderedDict(
        sorted(
            (name, p)
            for name, p in parameter_model.named_parameters()
            if p.requires_grad
        )
    )

    if set(parameters) != local_names:
        raise RuntimeError("精度准备过程中参数布局发生变化")

    with torch.no_grad():
        for name, p in parameters.items():
            if p.dtype != torch.float32:
                raise RuntimeError(
                    f"可训练参数必须为 FP32：{name}"
                )
            p.copy_(base_cpu[name].to(device))

    accumulator = OrderedDict(
        (
            name,
            torch.zeros_like(
                p, dtype=torch.float32, device=device
            ),
        )
        for name, p in parameters.items()
    )

    # ---------- 4. 本任务随机种子 ----------
    if seed is None:
        seed_text = (
            f"{int(self.cfg.seed)}:"
            f"{client_id}:{sequence}:{base_version}:raw_gradient"
        )
        seed = int.from_bytes(
            hashlib.sha256(
                seed_text.encode("utf-8")
            ).digest()[:8],
            "little",
        )

    if isinstance(seed, bool) or not isinstance(
            seed, numbers.Integral
    ):
        raise TypeError("seed 必须是整数")

    seed = int(seed) % (2 ** 63 - 1)

    # 保存所有子模块的训练/评估状态，结束时恢复。
    original_modes = [
        (module, module.training)
        for module in model.modules()
    ]

    cuda_devices = (
        [device.index] if device.type == "cuda" else []
    )

    losses = []
    batch_sizes = []
    valid_token_counts = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    try:
        # 隔离本任务的 PyTorch RNG，避免改变外部 RNG 状态。
        # DataLoader 自带 generator/worker 的状态需由上层另行管理。
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)

            model.train()

            # ---------- 5. 准备微批次迭代器 ----------
            if microbatches is not None:
                iterator = iter(microbatches)
            else:
                # 保持独立迭代器，不在每次上传时重取首批数据。
                if not hasattr(self, "_raw_gradient_iterator"):
                    loader = self.ctx.get("train_loader")

                    if isinstance(loader, ReIterator):
                        loader = loader.loader

                    if loader is None:
                        dataset = self.ctx.get("train_data")

                        if dataset is None:
                            raise RuntimeError(
                                "没有可用的训练数据或 DataLoader"
                            )

                        if isinstance(dataset, dict):
                            dataset = WrapDataset(dataset)
                        elif not isinstance(dataset, Dataset):
                            raise TypeError(
                                "不支持当前 train_data 类型"
                            )

                        loader = get_dataloader(
                            dataset, self.cfg, "train"
                        )

                    if len(loader) == 0:
                        raise RuntimeError(
                            "训练 DataLoader 为空；"
                            "请检查数据量、batch_size 和 drop_last"
                        )

                    self._raw_gradient_iterator = ReIterator(
                        loader
                    )

                iterator = self._raw_gradient_iterator

            # ---------- 6. 固定参数，计算 K 个梯度 ----------
            with torch.enable_grad():
                for microbatch_index in range(K):
                    try:
                        batch = next(iterator)
                    except StopIteration as error:
                        raise RuntimeError(
                            f"微批次不足：需要 {K} 个，"
                            f"实际只有 {microbatch_index} 个"
                        ) from error

                    if not isinstance(batch, Mapping):
                        raise TypeError(
                            "微批次必须是包含 input_ids、labels "
                            "的字典"
                        )

                    for key in ("input_ids", "labels"):
                        if key not in batch:
                            raise KeyError(
                                f"微批次缺少字段：{key}"
                            )

                    input_ids = batch["input_ids"].to(
                        device=device, dtype=torch.long
                    )
                    labels = batch["labels"].to(
                        device=device, dtype=torch.long
                    )

                    if (
                            input_ids.ndim != 2
                            or labels.shape != input_ids.shape
                            or input_ids.shape[1] < 2
                    ):
                        raise ValueError(
                            "因果语言模型要求 input_ids、labels "
                            "形状均为 [batch_size, sequence_length]，"
                            "且 sequence_length>=2"
                        )

                    # HF 因果语言模型内部进行 next-token shift。
                    valid_tokens = int(
                        labels[:, 1:].ne(-100).sum().item()
                    )
                    if valid_tokens == 0:
                        raise ValueError(
                            "当前微批次没有有效预测标签"
                        )

                    forward_args = {
                        "input_ids": input_ids,
                        "labels": labels,
                        "use_cache": False,
                        "return_dict": True,
                    }

                    if batch.get("attention_mask") is not None:
                        forward_args["attention_mask"] = (
                            batch["attention_mask"].to(device)
                        )

                    # 不将 instruction/input/output 等文本字段
                    # 传入模型 forward。
                    model.zero_grad(set_to_none=True)

                    with torch.autocast(
                            device_type=device.type,
                            dtype=(
                                    torch.bfloat16 if use_amp else None
                            ),
                            enabled=use_amp,
                    ):
                        outputs = model(**forward_args)
                        loss = outputs.loss

                    if loss is None or loss.numel() != 1:
                        raise RuntimeError(
                            "模型没有返回标量 loss"
                        )
                    if not torch.isfinite(loss.detach()).item():
                        raise FloatingPointError(
                            f"第 {microbatch_index} 个微批次 "
                            "loss 为 NaN/Inf"
                        )

                    # 没有 optimizer.step()、梯度缩放或裁剪。
                    loss.backward()

                    with torch.no_grad():
                        for name, p in parameters.items():
                            if p.grad is None:
                                raise RuntimeError(
                                    f"参数未得到梯度：{name}"
                                )
                            if p.grad.is_sparse:
                                raise RuntimeError(
                                    "此实现不支持稀疏梯度"
                                )
                            if p.grad.dtype != torch.float32:
                                raise RuntimeError(
                                    f"梯度不是 FP32：{name}"
                                )
                            if not torch.isfinite(
                                    p.grad
                            ).all().item():
                                raise FloatingPointError(
                                    f"梯度存在 NaN/Inf：{name}"
                                )

                            accumulator[name].add_(
                                p.grad.detach()
                            )

                    losses.append(
                        float(loss.detach().float().item())
                    )
                    batch_sizes.append(int(input_ids.shape[0]))
                    valid_token_counts.append(valid_tokens)

                    del outputs, loss, forward_args

        # ---------- 7. 一次性平均并复制到 CPU ----------
        gradient = OrderedDict()

        with torch.no_grad():
            for name, total in accumulator.items():
                if not torch.isfinite(total).all().item():
                    raise FloatingPointError(
                        f"累计梯度存在 NaN/Inf：{name}"
                    )

                gradient[name] = (
                    total.detach().cpu().contiguous().clone()
                )

        # 检查 K 个微批次期间，可训练参数没有变化。
        if verify_parameters:
            with torch.no_grad():
                for name, p in parameters.items():
                    actual = p.detach().cpu()
                    if not torch.equal(actual, base_cpu[name]):
                        raise RuntimeError(
                            "梯度采集期间参数发生变化："
                            f"{name}。请检查并发更新或自定义钩子"
                        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        elapsed_seconds = time.perf_counter() - start

        # 仅用于日志，不参与优化器计算。
        squared_norm = sum(
            float(g.double().square().sum().item())
            for g in gradient.values()
        )

        return {
            "kind": "raw_gradient",
            "client_id": client_id,
            "sequence": sequence,
            "base_version": base_version,

            "microbatches": K,
            "normalization": "sum_of_microbatch_gradients",
            "gradient_dtype": "float32",
            "precision": precision,

            "layout": layout,
            "layout_hash": layout_hash,
            "base_fingerprint": base_fingerprint,

            # CPU FP32 张量字典，未做重要性加权。
            "gradient": gradient,

            "metrics": {
                "mean_microbatch_loss": sum(losses) / K,
                "microbatch_losses": losses,
                "microbatch_sizes": batch_sizes,
                "valid_tokens_per_microbatch": valid_token_counts,
                "total_samples": sum(batch_sizes),
                "total_valid_prediction_tokens": sum(
                    valid_token_counts
                ),
                "gradient_l2": squared_norm ** 0.5,
                "elapsed_seconds": elapsed_seconds,
                "seed": seed,
            },
        }

    finally:
        # 成功、失败都会清理残留梯度并恢复模型模式。
        model.zero_grad(set_to_none=True)
        for module, training in original_modes:
            module.training = training