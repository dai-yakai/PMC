from collections import deque

import time
import logging
import numpy as np
import torch
from federatedscope.core.aggregators import Aggregator

logger = logging.getLogger(__name__)

class PMCAdapterAggregator(Aggregator):
    """
    适配器：让框架的标准 aggregate() 接口能驱动基于逐包更新的 RawGradientAggregator
    """
    def __init__(self, model, device, config):
        super().__init__()
        self.model = model
        self.device = device
        self.config = config

        client_num = config.federate.client_num
        self.p = np.ones(client_num) / client_num 
        method = config.pmc.get('method', 'pmc')
        
        with torch.no_grad():
            # GPU OOM
            # theta = torch.cat([v.view(-1) for v in model.parameters()]).cpu().numpy()
            # transfer to CPU
            theta_list = []
            for name, v in model.named_parameters():
                if 'lora' in name:
                    theta_list.append(v.detach().cpu().view(-1).numpy())
            theta = np.concatenate(theta_list)
        
        self.core = RawGradientAggregator(
            theta=theta,
            p=self.p,
            q=None,
            probability=config.pmc.get('probability', 'oracle'),
            method=method,
            lr=config.pmc.get('server_lr', 2e-4)
        )
        
        # 记录每个客户端的 sequence，用于去重
        self.sequences = {}

    def aggregate(self, model_para_all):
        """
        适配框架标准接口，解析异步返回的字典结构，并驱动 RawGradientAggregator
        """
        if not isinstance(model_para_all, dict):
            raise TypeError("PMC requires the server aggregation input dictionary")

        feedbacks = model_para_all["client_feedback"]
        feedback_meta = model_para_all.get("staleness")

        if not isinstance(feedback_meta, (list, tuple)) or (
            len(feedback_meta) != len(feedbacks)
        ):
            raise ValueError(
                "PMC requires one (client_id, round_staleness) pair per feedback"
            )

        for feedback, (client_id, round_staleness) in zip(
            feedbacks, feedback_meta
        ):
            client_id = int(client_id)
            if not 1 <= client_id <= self.config.federate.client_num:
                raise ValueError(f"Invalid FederatedScope client ID: {client_id}")

            client_idx = client_id - 1

            if isinstance(feedback, (tuple, list)):
                _, model_para = feedback
            elif isinstance(feedback, dict):
                model_para = feedback
            else:
                raise TypeError(f"Unexpected feedback type: {type(feedback)}")

            # 尝试获取 client_id，如果拿不到，就用循环索引暂代
            # client_id = feedback[0] if isinstance(feedback, (tuple, list)) and isinstance(feedback[0], int) else idx
            # client_idx = client_id - 1 if client_id > 0 else idx

            with torch.no_grad():
                h_list = []
                for name, v in model_para.items():
                    if 'lora' in name and isinstance(v, torch.Tensor):
                        h_list.append(v.detach().cpu().view(-1).numpy())
                
                if not h_list:
                    logger.warning(f"Client {client_id} 没有上传 LoRA 参数，跳过。")
                    continue
                    
                h = np.concatenate(h_list).astype(np.float32) - self.core.theta
                local_lr = self.config.train.optimizer.lr
                h = -h / local_lr
                
            seq = self.sequences.get(client_idx, 0)
            base_version = self.core.version
            
            try:
                res = self.core.apply(
                    client=client_idx, 
                    sequence=seq, 
                    base_version=base_version, 
                    gradient=h
                )
                
                if res["accepted"]:
                    self.sequences[client_idx] = seq + 1
                    staleness = res["staleness"]       
                    weight = res["weight"]          
                    q_used = res["q_used"]         
                    count = self.core.counts[client_idx] 
                    
                    logger.info(
                        f"PMC_STEP | client_id={client_id} | "
                        f"client_idx={client_idx} | "
                        f"base_ver={base_version} | "
                        f"round_staleness={round_staleness} | "
                        f"core_staleness={staleness} | "
                        f"arrival_cnt={count} | "
                        f"weight={weight:.4f} | q_used={q_used:.4f}"
                    )
                else:
                    logger.info(f"Client {client_id} 更新被拒绝: {res.get('reason', 'unknown')}")
                    
            except Exception as e:
                logger.warning(f"Failed to apply gradient from client {client_id}: {e}")

        new_state_dict = {}
        offset = 0
        for name, param in self.model.named_parameters():
            if 'lora' in name:
                size = param.numel()
                new_val = self.core.theta[offset: offset+size]
                new_state_dict[name] = torch.tensor(new_val, device=param.device).view(param.shape)
                offset += size
            else:
                new_state_dict[name] = param.detach()
        
        return new_state_dict



class RawGradientAggregator:
    """Apply one client gradient at a time using IS-Adam or PMC."""

    def __init__(
        self,
        theta,
        p,
        q,
        *,
        probability="estimated",
        method="pmc",
        lr=2e-4,
        beta1=0.9,
        beta2=0.99,
        epsilon=1e-8,
        window=4096,
    ):
        self.theta = np.asarray(theta, dtype=np.float32).copy()
        self.p = np.asarray(p, dtype=np.float64).copy()
        if q is not None:
            self.q = np.asarray(q, dtype=np.float64).copy()
            if self.p.shape != self.q.shape:
                raise ValueError("p and q must have the same shape")
        else:
            self.q = None

        if self.theta.ndim != 1 or not np.isfinite(self.theta).all():
            raise ValueError("theta must be a finite flat parameter vector")
        if q is not None:
            self.q = np.asarray(q, dtype=np.float64).copy()
            if self.p.shape != self.q.shape:
                raise ValueError("p and q must have the same shape")
        else:
            self.q = None
        # if self.p.shape != self.q.shape:
            # raise ValueError("p and q must have the same shape")
        # for name, values in (("p", self.p), ("q", self.q)):
        #     if (
        #         values.ndim != 1
        #         or values.size == 0
        #         or not np.isfinite(values).all()
        #         or (values <= 0).any()
        #         or not np.isclose(values.sum(), 1.0)
        #     ):
        #         raise ValueError(f"{name} must be a positive probability vector")
        if method not in {"pmc", "is"}:
            raise ValueError("method must be 'pmc' or 'is'")
        if probability not in {"oracle", "estimated"}:
            raise ValueError("probability must be 'oracle' or 'estimated'")
        if not np.isfinite([lr, epsilon]).all() or lr <= 0 or epsilon <= 0:
            raise ValueError("lr and epsilon must be finite and positive")
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1) or window < 1:
            raise ValueError("Invalid betas or arrival window length")

        self.method = method
        self.probability = probability
        self.lr = lr
        self.beta1, self.beta2 = beta1, beta2
        self.epsilon = epsilon
        self.window = window
        self.smoothing = float(self.p.size)

        self.m = np.zeros_like(self.theta)
        self.v = np.zeros_like(self.theta)
        self.version = 0
        self.last_sequence = np.full(self.p.size, -1, dtype=np.int64)
        self.arrivals = deque()
        self.counts = np.zeros(self.p.size, dtype=np.int64)

    def snapshot(self):
        return self.version, self.theta.copy()

    def apply(self, client, sequence, base_version, gradient):
        if not 0 <= client < self.p.size:
            raise ValueError("Unknown client index")
        previous_sequence = self.last_sequence[client]
        if sequence <= previous_sequence:
            return {"accepted": False, "reason": "duplicate"}
        if sequence != previous_sequence + 1:
            raise ValueError("Unexpected client sequence")
        if not 0 <= base_version <= self.version:
            raise ValueError("Invalid base version")

        h = np.asarray(gradient, dtype=np.float32)
        if h.shape != self.theta.shape or not np.isfinite(h).all():
            raise ValueError("Gradient shape or value is invalid")

        # Estimate the arrival probability from previously applied packets.
        q_hat = (self.counts + self.smoothing * self.p) / (
            len(self.arrivals) + self.smoothing
        )
        q_used = self.q[client] if self.probability == "oracle" else q_hat[client]
        weight = float(self.p[client] / q_used)

        u = weight * h
        z = weight * np.square(h) if self.method == "pmc" else np.square(u)
        new_m = self.beta1 * self.m + (1.0 - self.beta1) * u
        new_v = self.beta2 * self.v + (1.0 - self.beta2) * z
        next_version = self.version + 1

        m_hat = new_m / (1.0 - self.beta1 ** next_version)
        v_hat = new_v / (1.0 - self.beta2 ** next_version)
        new_theta = self.theta - self.lr * m_hat / (
            np.sqrt(v_hat) + self.epsilon
        )

        if not all(np.isfinite(x).all() for x in (new_m, new_v, new_theta)):
            raise FloatingPointError("Non-finite server update")

        staleness = self.version - base_version
        self.theta[:] = new_theta
        self.m[:] = new_m
        self.v[:] = new_v
        self.last_sequence[client] = sequence
        self.version = next_version

        # Count this packet after applying the update.
        self.arrivals.append(client)
        self.counts[client] += 1
        if len(self.arrivals) > self.window:
            self.counts[self.arrivals.popleft()] -= 1

        return {
            "accepted": True,
            "staleness": staleness,
            "q_used": float(q_used),
            "weight": weight,
        }