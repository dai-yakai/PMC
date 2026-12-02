import torch
import logging
try:
    import deepspeed
    from deepspeed import DeepSpeedEngine
except:
    deepspeed = None
    DeepSpeedEngine = None
from federatedscope.register import register_trainer
from federatedscope.core.trainers import GeneralTorchTrainer
from federatedscope.core.trainers.context import CtxVar
from federatedscope.core.trainers.enums import MODE, LIFECYCLE
from federatedscope.core.monitors.monitor import Monitor
from federatedscope.core.auxiliaries.optimizer_builder import get_optimizer
from federatedscope.core.auxiliaries.scheduler_builder import get_scheduler
from federatedscope.llm.model.adapter_builder import AdapterModel
from federatedscope.llm.dataset.llm_dataset import DefaultToken   # added by me, for gsm8k evaluation
from federatedscope.llm.misc.fschat import FSChatBot_My   # added by me, for gsm8k evaluation
from federatedscope.llm.eval.eval_for_gsm8k.eval import *   # added by me, for gsm8k evaluation
from federatedscope.llm.dataset.llm_dataset import PROMPT_DICT   # added by me, for gsm8k evaluation

logger = logging.getLogger(__name__)


class LLMTrainer(GeneralTorchTrainer):
    def _hook_on_fit_start_numerical_precision(self, ctx):
        if self.cfg.train.is_enable_half:
            if not ctx.cfg.llm.deepspeed.use:
                ctx.model = ctx.model.half()

    def _hook_on_fit_start_init(self, ctx):
        if ctx.cfg.llm.deepspeed.use:
            # Enable deepspeed
            # TODO: save ctx.optimizer and ctx.scheduler
            # TODO: should clients share the same `ctx.model_engine`?
            assert deepspeed is not None, "Please install deepspeed."
            if not hasattr(ctx, 'model_engine'):
                ctx.model_engine, ctx.optimizer, _, ctx.scheduler = \
                    deepspeed.initialize(
                        config=ctx.cfg.llm.deepspeed.ds_config,
                        model=ctx.model,
                        model_parameters=filter(lambda p: p.requires_grad,
                                                ctx.model.parameters()),
                    )
            # Enable all cards from 0
            ctx.device = ctx.model_engine.local_rank
            if ctx.cfg.train.is_enable_half:
                ctx.fp16 = ctx.model_engine.fp16_enabled()
        else:
            # prepare model and optimizer
            ctx.model.to(ctx.device)
            if ctx.cur_mode in [MODE.TRAIN, MODE.FINETUNE]:
                # Initialize optimizer here to avoid the reuse of optimizers
                # across different routines
                ctx.optimizer = get_optimizer(
                    ctx.model, **ctx.cfg[ctx.cur_mode].optimizer)
                ctx.scheduler = get_scheduler(
                    ctx.optimizer, **ctx.cfg[ctx.cur_mode].scheduler)

        # prepare statistics
        ctx.loss_batch_total = CtxVar(0., LIFECYCLE.ROUTINE)
        ctx.loss_regular_total = CtxVar(0., LIFECYCLE.ROUTINE)
        ctx.num_samples = CtxVar(0, LIFECYCLE.ROUTINE)
        ctx.ys_true = CtxVar([], LIFECYCLE.ROUTINE)
        ctx.ys_prob = CtxVar([], LIFECYCLE.ROUTINE)
        
        # added by me, for gsm8k evaluation
        if not hasattr(ctx, 'val_loader_copy'):
            ctx.val_loader_copy = ctx.val_loader
        
    def _hook_on_batch_forward(self, ctx):
        input_ids = ctx.data_batch['input_ids'].to(ctx.device)
        labels = ctx.data_batch['labels'].to(ctx.device)
        attention_mask = ctx.data_batch['attention_mask'].to(ctx.device)

        if ctx.cfg.llm.deepspeed.use:
            outputs = ctx.model_engine(input_ids=input_ids,
                                       labels=labels,
                                       attention_mask=attention_mask)
        else:
            outputs = ctx.model(input_ids=input_ids,
                                labels=labels,
                                attention_mask=attention_mask)

        logits = outputs.logits
        loss = outputs.loss
        if torch.isnan(loss):
            ctx.skip_this_batch = CtxVar(True, LIFECYCLE.BATCH)
            logger.warning('Skip the batch due to the loss is NaN, '
                           'it may be caused by exceeding the precision or '
                           'invalid labels.')
        else:
            ctx.skip_this_batch = CtxVar(False, LIFECYCLE.BATCH)

        ctx.y_true = CtxVar(labels, LIFECYCLE.BATCH)
        ctx.y_prob = CtxVar(logits, LIFECYCLE.BATCH)

        ctx.loss_batch = CtxVar(loss, LIFECYCLE.BATCH)
        ctx.batch_size = CtxVar(len(labels), LIFECYCLE.BATCH)

    def _hook_on_batch_backward(self, ctx):
        if ctx.skip_this_batch:
            return

        if ctx.cfg.llm.deepspeed.use:
            ctx.model_engine.backward(ctx.loss_task)
            ctx.model_engine.step()
        else:
            ctx.optimizer.zero_grad()
            ctx.loss_task.backward()

            if ctx.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(ctx.model.parameters(),
                                               ctx.grad_clip)

            ctx.optimizer.step()
        if ctx.scheduler is not None:
            ctx.scheduler.step()

    def collect_raw_gradient(
        self,
        base_parameters,
        K,
        *,
        client_id,
        sequence,
        base_version,
        precision="bf16",
        microbatches=None,
    ):
        """Collect the mean gradient of K microbatches at one base snapshot.

        Average valid target-token losses within each sequence, then average
        over B sequences and K microbatches. Return CPU FP32 gradients.
        """
        from collections.abc import Mapping
        from numbers import Integral

        import torch
        from torch.nn import functional as F
        from torch.utils.data import Dataset

        from federatedscope.core.auxiliaries.ReIterator import ReIterator
        from federatedscope.core.auxiliaries.dataloader_builder import (
            get_dataloader,
        )
        from federatedscope.core.data.wrap_dataset import WrapDataset
        from federatedscope.llm.model.adapter_builder import AdapterModel

        for name, value in (
            ("K", K),
            ("client_id", client_id),
            ("sequence", sequence),
            ("base_version", base_version),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer")

        K = int(K)
        B = int(self.cfg.dataloader.batch_size)
        if K <= 0 or B <= 0:
            raise ValueError("K and the configured batch size must be positive")
        if min(client_id, sequence, base_version) < 0:
            raise ValueError("Client ID, sequence, and base version must be nonnegative")
        if precision not in {"fp32", "bf16"}:
            raise ValueError("precision must be 'fp32' or 'bf16'")
        if self.cfg.llm.deepspeed.use:
            raise RuntimeError("Raw gradient collection requires DeepSpeed to be disabled")
        if not isinstance(base_parameters, Mapping):
            raise TypeError("base_parameters must be a parameter mapping")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Raw gradient collection requires autograd")

        device_spec = self.ctx.device
        if isinstance(device_spec, Integral):
            device_spec = f"cuda:{int(device_spec)}"
        device = torch.device(device_spec)

        if device.type not in {"cpu", "cuda"}:
            raise ValueError("Expected a CPU or CUDA device")
        if precision == "bf16" and device.type != "cuda":
            raise ValueError("Use precision='fp32' on CPU")

        model = self.ctx.model
        model.to(device)

        # Use the same parameter names as AdapterModel.state_dict().
        parameter_model = model.model if isinstance(model, AdapterModel) else model
        named_params = dict(sorted(
            (name, param)
            for name, param in parameter_model.named_parameters()
            if param.requires_grad
        ))
        if not named_params:
            raise RuntimeError("No trainable parameters found")

        missing = sorted(named_params.keys() - base_parameters.keys())
        unexpected = sorted(base_parameters.keys() - named_params.keys())
        if missing or unexpected:
            raise ValueError(
                f"Parameter keys differ from the base snapshot: "
                f"missing={missing[:5]}, unexpected={unexpected[:5]}"
            )

        # Validate the entire snapshot before copying values into the model.
        base_snapshot = {}
        for name, param in named_params.items():
            if param.dtype != torch.float32:
                raise TypeError(f"Trainable parameter must be FP32: {name}")

            value = torch.as_tensor(base_parameters[name]).detach()
            if value.shape != param.shape or not value.is_floating_point():
                raise ValueError(f"Invalid base tensor for {name}")

            value = value.to(device="cpu", dtype=torch.float32).clone()
            if not torch.isfinite(value).all().item():
                raise FloatingPointError(f"Non-finite base tensor: {name}")
            base_snapshot[name] = value

        # Keep a separate iterator for raw gradient collection.
        if microbatches is not None:
            iterator = iter(microbatches)
        else:
            iterator = getattr(self, "_raw_gradient_iterator", None)
            if iterator is None:
                loader = self.ctx.get("train_loader")
                if isinstance(loader, ReIterator):
                    loader = loader.loader

                if loader is None:
                    dataset = self.ctx.get("train_data")
                    if isinstance(dataset, dict):
                        dataset = WrapDataset(dataset)
                    if not isinstance(dataset, Dataset):
                        raise RuntimeError("No supported client training dataset found")
                    loader = get_dataloader(dataset, self.cfg, "train")

                if len(loader) == 0:
                    raise RuntimeError("The client training loader is empty")

                iterator = ReIterator(loader)
                self._raw_gradient_iterator = iterator

        # Load the base snapshot once for all K microbatches.
        with torch.no_grad():
            for name, param in named_params.items():
                param.copy_(base_snapshot[name])

        parameters = tuple(named_params.values())
        gradient_sum = {
            name: torch.zeros_like(param, dtype=torch.float32)
            for name, param in named_params.items()
        }
        module_modes = [(module, module.training) for module in model.modules()]
        total_samples = 0
        total_valid_tokens = 0

        try:
            model.train()

            with torch.enable_grad():
                for index in range(K):
                    try:
                        batch = next(iterator)
                    except StopIteration as exc:
                        raise RuntimeError(
                            f"Expected {K} microbatches, received {index}"
                        ) from exc

                    input_ids = batch["input_ids"].to(device=device, dtype=torch.long)
                    labels = batch["labels"].to(device=device, dtype=torch.long)

                    if (
                        input_ids.ndim != 2
                        or labels.shape != input_ids.shape
                        or input_ids.size(1) < 2
                    ):
                        raise ValueError(
                            "Expected input_ids and labels with shape [B, L], L >= 2"
                        )
                    if input_ids.size(0) != B:
                        raise ValueError(
                            f"Microbatch {index}: expected {B} sequences, "
                            f"received {input_ids.size(0)}"
                        )

                    # Count valid next-token targets after the causal shift.
                    shifted_labels = labels[:, 1:]
                    valid_tokens = shifted_labels.ne(-100).sum(dim=1)
                    if (valid_tokens == 0).any().item():
                        raise ValueError(
                            f"Microbatch {index} contains a sequence "
                            "with no valid target tokens"
                        )

                    model_inputs = {
                        "input_ids": input_ids,
                        "use_cache": False,
                        "return_dict": True,
                    }
                    if batch.get("attention_mask") is not None:
                        model_inputs["attention_mask"] = batch["attention_mask"].to(device)

                    # Request logits so loss reduction is controlled here.
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=(precision == "bf16"),
                    ):
                        logits = model(**model_inputs).logits

                    shifted_logits = logits[:, :-1, :]
                    token_losses = F.cross_entropy(
                        shifted_logits.float().reshape(-1, shifted_logits.size(-1)),
                        shifted_labels.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).reshape_as(shifted_labels)

                    # Give each sequence equal weight regardless of target length.
                    sequence_losses = token_losses.sum(dim=1) / valid_tokens
                    microbatch_loss = sequence_losses.mean()

                    if not torch.isfinite(microbatch_loss.detach()).item():
                        raise FloatingPointError(f"Non-finite loss in microbatch {index}")

                    # Scale by 1/K before differentiation and accumulate in FP32.
                    gradients = torch.autograd.grad(microbatch_loss / K, parameters)
                    for name, grad in zip(named_params, gradients):
                        gradient_sum[name].add_(grad.detach().float())

                    total_samples += B
                    total_valid_tokens += int(valid_tokens.sum().item())

                    del logits, shifted_logits, token_losses, sequence_losses
                    del microbatch_loss, gradients

            gradient = {}
            for name, total in gradient_sum.items():
                value = total.detach().cpu().contiguous()
                if not torch.isfinite(value).all().item():
                    raise FloatingPointError(f"Non-finite accumulated gradient: {name}")
                gradient[name] = value

            return {
                "kind": "raw_gradient",
                "client_id": int(client_id),
                "sequence": int(sequence),
                "base_version": int(base_version),
                "microbatches": K,
                "sequences_per_microbatch": B,
                "normalization": "mean_over_microbatches_and_sequences",
                "total_samples": total_samples,
                "total_valid_prediction_tokens": total_valid_tokens,
                "gradient": gradient,
            }

        finally:
            # Restore the original training mode of every module.
            for module, was_training in module_modes:
                module.training = was_training

    def _hook_on_batch_end(self, ctx):
        if ctx.skip_this_batch:
            if ctx.cfg.llm.retry_on_nan_loss:
                # Retry with new data in train and finetune
                if ctx.cur_mode == MODE.TRAIN:
                    self._run_batch(self.hooks_in_train, run_step=1)
                elif ctx.cur_mode == MODE.FINETUNE:
                    self._run_batch(self.hooks_in_ft, run_step=1)
            return

        ctx.num_samples += ctx.batch_size
        ctx.loss_batch_total += ctx.loss_batch.item() * ctx.batch_size
        ctx.loss_regular_total += float(ctx.get("loss_regular", 0.))

    def _hook_on_fit_end(self, ctx):
        pass
        avg_loss = 0 if float(
            ctx.num_samples) == 0 else ctx.loss_batch_total / float(
                ctx.num_samples)
        eval_results = {
                f'{ctx.cur_split}_loss': ctx.loss_batch_total,
                f'{ctx.cur_split}_total': ctx.num_samples,
                f'{ctx.cur_split}_avg_loss': avg_loss,
        }
        
        # added by me, evaluating on GSM8K dataset
        if ctx.cur_mode == MODE.TEST:
            fschatbot = FSChatBot_My(ctx.model.cpu(), ctx.cfg)
            answers = []
            for batch in ctx.val_loader_copy:
                for instruction, _, output in zip(batch['instruction'], batch['input'], batch['output']):
                    input_text = build_prompt(instruction, N_SHOT, COT_FLAG)
                    generate_kwargs = dict(max_new_tokens=256, top_p=0.95, temperature=0.8)
                    model_completion = fschatbot.generate(input_text, generate_kwargs)
                    model_answer = clean_answer(model_completion)
                    is_cor = is_correct(model_answer, output)
                    answers.append(is_cor)
                    print(f'Question: {instruction}\n\n'
                          f'Answers: {extract_answer_from_output(output)}\n\n'
                          f'Model Answers: {model_answer}\n\n'
                          f'Model Completion: {model_completion}\n\n'
                          f'Is correct: {is_cor}\n\n')

                    print(f'Num of total question: {len(answers)}, '
                          f'correct num: {sum(answers)}, '
                          f'correct rate: {float(sum(answers))/len(answers)}.')
            eval_results[f'{ctx.cur_split}_acc'] = float(sum(answers))/len(answers)
        
        setattr(ctx, 'eval_metrics', eval_results)
                
        # # TODO: make this as a hook function
        # # Move trainable part to `cpu`, which can save memory but cost time
        # if ctx.cfg.llm.adapter.mv_to_cpu:
        #     for p in ctx.model.parameters():
        #         if p.requires_grad:
        #             p.data = p.to('cpu')
        #             if p.grad is not None:
        #                 p.grad.data = p.grad.to('cpu')

    def _hook_on_batch_forward_flop_count(self, ctx):
        """
        The monitoring hook to calculate the flops during the fl course

        Note:
          For customized cases that the forward process is not only \
          based on ctx.model, please override this function (inheritance \
          case) or replace this hook (plug-in case)

          The modified attributes and according operations are shown below:
            ==================================  ===========================
            Attribute                           Operation
            ==================================  ===========================
            ``ctx.monitor``                     Track average flops
            ==================================  ===========================
        """

        # The process may occupy a large amount of video memory
        # if the garbage collection is not triggered in time
        # when there is plenty of video memory left. Set
        # `eval.count_flops = False` to avoid this.
        if not isinstance(ctx.monitor, Monitor):
            logger.warning(
                f"The trainer {type(self)} does contain a valid monitor, "
                f"this may be caused by initializing trainer subclasses "
                f"without passing a valid monitor instance."
                f"Please check whether this is you want.")
            return

        if self.cfg.eval.count_flops and ctx.monitor.flops_per_sample == 0:
            # calculate the flops_per_sample
            try:
                input_ids = ctx.data_batch['input_ids'].to(ctx.device)
                labels = ctx.data_batch['labels'].to(ctx.device)
                attention_mask = ctx.data_batch['attention_mask'].to(
                    ctx.device)
                from fvcore.nn import FlopCountAnalysis
                if isinstance(ctx.model, AdapterModel):
                    flops_one_batch = FlopCountAnalysis(
                        ctx.model.model,
                        inputs=(input_ids, attention_mask)).total()
                else:
                    flops_one_batch = FlopCountAnalysis(
                        ctx.model, inputs=(input_ids, attention_mask)).total()
                ctx.monitor.track_avg_flops(flops_one_batch, ctx.batch_size)
            except Exception as e:
                logger.warning("When using count flops functions, torch's "
                               "garbage collection mechanism may not be "
                               "timely resulting in OOM, please set "
                               "`cfg.eval.count_flops` to `False` "
                               "to avoid error or warning like this.")
                logger.error(e)
                # Raise warning at the first failure
                logger.warning(
                    "current flop count implementation is for general LLM "
                    "trainer case: "
                    "1) ctx.data_batch contains [input_ids, labels, "
                    "attn_mask]; and 2) the ctx.model takes first two "
                    "arguments should be and attention_mask. "
                    "If ctx.model is an adapter model, the model in 2) has "
                    "been replaced by ctx.model.model. "
                    "Please check the forward format or implement your own "
                    "flop_count function")
                ctx.monitor.flops_per_sample = -1

        # by default, we assume the data has the same input shape,
        # thus simply multiply the flops to avoid redundant forward
        ctx.monitor.total_flops += ctx.monitor.flops_per_sample * \
            ctx.batch_size


def call_llm_trainer(trainer_type):
    if trainer_type == 'llmtrainer':
        trainer_builder = LLMTrainer
        return trainer_builder


register_trainer('llmtrainer', call_llm_trainer)
