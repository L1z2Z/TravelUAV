import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Any, Optional
import os
from .memory_utils import masked_mean_pool
from .types import Anchor, TriggerInfo, WorkingMemory, WorkingMemoryGenerator, TaskMemoryGraph, TaskMemoryEdge, OpenMemoryBuffer
from .hyper_parameter import MEMORY_MANAGER_ROUTE_THRESHOLD , TASK_WINDOW_ENTER , TASK_WINDOW_EXIT


class MemoryManager(nn.Module):
    def __init__(self):
        super(MemoryManager, self).__init__()
        self.working_memory = WorkingMemory(
            current_anchor=None,
            M_wsem=None,
            M_wenv=None,
            M_detail=None
        )
        # Per-batch storages. Each batch element corresponds to an independent task.
        self.task_graph: list[TaskMemoryGraph] = []
        self.open_buffer: list[OpenMemoryBuffer] = []
        self.working_memory_generator = None
        self.instruction_embeds = None
        self.instruction_attention_mask = None

        self._route_step: int = 0
        # Per-batch task-window state.
        self._in_task_window: list[bool] = []
        self._task_consecutive: list[int] = []
        self._open_consecutive_in_window: list[int] = []
        self._task_window_start_step: list[Optional[int]] = []

    def update_instruction_embedding(
        self,
        instruction_embeds: torch.Tensor,
        instruction_attention_mask: Optional[torch.Tensor] = None,
    ):
        self.instruction_embeds = instruction_embeds
        self.instruction_attention_mask = instruction_attention_mask

 

    def update_working_memory(
        self,
        raw_image_features: torch.Tensor,
        semantic_memory: torch.Tensor,
        d_llm: int,
        semantic_key_padding_mask: Optional[torch.Tensor] = None,
        anchor: Anchor = None,
    ):
        def _ensure_working_memory_generator(self, raw_image_features: torch.Tensor, d_llm: int):
            if self.working_memory_generator is not None:
                return

            self.working_memory_generator = WorkingMemoryGenerator(
                d_in=int(raw_image_features.shape[-1]),
                d_llm=d_llm,
                n_sem=2,
            ).to(device=raw_image_features.device, dtype=raw_image_features.dtype)

        _ensure_working_memory_generator(self, raw_image_features=raw_image_features, d_llm=d_llm)

        if semantic_key_padding_mask is not None:
            semantic_key_padding_mask = semantic_key_padding_mask.to(device=raw_image_features.device)

        self.working_memory = self.working_memory_generator(
            raw_image_features=raw_image_features,
            semantic_feature=semantic_memory,
            semantic_key_padding_mask=semantic_key_padding_mask,
            anchor=anchor,
        )

    def memory_storge(self):
        self.route_working_memory()

    def route_working_memory(self):
        """Route current working memory into task memory or open memory.

        This function updates internal storages (task graph / open buffer) and
        task-window state. It does not return any value.
        """
        wm = self.working_memory

        anchors = self.working_memory.current_anchor
        # if anchors is None:
            # self._route_step += 1
            # return None

        if isinstance(anchors, (list, tuple)):
            batch_size = len(anchors)
        else:
            # Fallback: infer batch size from tensors if possible.
            if isinstance(wm.M_wenv, torch.Tensor) and wm.M_wenv.dim() >= 1:
                batch_size = int(wm.M_wenv.shape[0])
            else:
                batch_size = 1
            anchors = [anchors] if anchors is not None else [None for _ in range(batch_size)]

        # Ensure per-batch storages/state match current batch size.
        if len(self.task_graph) != batch_size:
            self.task_graph = [TaskMemoryGraph() for _ in range(batch_size)]
        if len(self.open_buffer) != batch_size:
            self.open_buffer = [OpenMemoryBuffer() for _ in range(batch_size)]
        if len(self._in_task_window) != batch_size:
            self._in_task_window = [False for _ in range(batch_size)]
            self._task_consecutive = [0 for _ in range(batch_size)]
            self._open_consecutive_in_window = [0 for _ in range(batch_size)]
            self._task_window_start_step = [None for _ in range(batch_size)]

        # 标记时间戳：必须修改 self.working_memory.current_anchor（后面还会用到）
        if isinstance(self.working_memory.current_anchor, (list, tuple)):
            for a in self.working_memory.current_anchor:
                if a is not None:
                    a.t = self._route_step
        else:
            if self.working_memory.current_anchor is not None:
                self.working_memory.current_anchor.t = self._route_step
        
        # 任务关联度判断
        # 分数越高，表示与当前任务越相关
        # Score is mapped to [0, 1] for thresholding.
        #import pdb; pdb.set_trace()
        # 检查一下instr和env是不是想要的

        # ---------- PDB manual debug (copy/paste into pdb) ----------
        # 1) Print prompts as raw text
        # print("=== prompts (raw) ===")
        # if prompts is None:
        #     print(None)
        # else:
        #     print("\n---\n".join(prompts))
        #
        # 2) Tokenize prompts with the tokenizer used for instruction_input_ids
        #    (This creates check_instruction_ids for manual comparison)
        # from transformers import AutoTokenizer
        # tok_path = getattr(self.config, "_name_or_path", None) or getattr(self.config, "name_or_path", None)
        # tokenizer = AutoTokenizer.from_pretrained(tok_path, use_fast=False)
        # if tokenizer.pad_token is None:
        #     tokenizer.pad_token = tokenizer.eos_token
        # check_instruction_ids = tokenizer(
        #     prompts,
        #     return_tensors="pt",
        #     padding=True,
        #     truncation=True,
        # ).input_ids
        # print("=== check_instruction_ids ===")
        # print(check_instruction_ids)
        #
        # 3) Print instruction_input_ids (provided by wrapper)
        # print("=== instruction_input_ids ===")
        # print(instruction_input_ids)
        # -----------------------------------------------------------

        # score_vec: [B] in [0, 1]
        if self.instruction_embeds is not None and wm.M_wenv is not None:
            instr = masked_mean_pool(
                self.instruction_embeds,
                self.instruction_attention_mask,
                dim=1,
            )  # [B, H]
            env = masked_mean_pool(wm.M_wenv, None, dim=1)  # [B, H]

            cos = F.cosine_similarity(instr, env, dim=-1)  # [B]
            score_vec = ((cos + 1.0) * 0.5).clamp(0.0, 1.0)
        else:
            score_vec = torch.zeros(batch_size, device=wm.M_wenv.device if isinstance(wm.M_wenv, torch.Tensor) else None)

        frame_step = int(self._route_step)

        for i in range(batch_size):
            # 若没有任务记忆，则强制路由到任务记忆
            if int(getattr(self.task_graph[i], "num_nodes", 0)) == 0:
                route = "task"
                reason = "start_node"
            else:
                score_i = float(score_vec[i].item())
                route = "task" if score_i >= float(MEMORY_MANAGER_ROUTE_THRESHOLD) else "open"
                reason = "relatedness_threshold"

            anchor_i = anchors[i]
            m_sem_i = wm.M_wsem[i : i + 1] if isinstance(wm.M_wsem, torch.Tensor) else wm.M_wsem
            m_env_i = wm.M_wenv[i : i + 1] if isinstance(wm.M_wenv, torch.Tensor) else wm.M_wenv
            m_detail_i = wm.M_detail[i : i + 1] if isinstance(wm.M_detail, torch.Tensor) else wm.M_detail

            if route == "task":
                if reason == "start_node":
                    # First node in task memory: no edge.
                    self.task_graph[i].initialize(
                        anchor=anchor_i,
                        m_sem=m_sem_i,
                        m_env=m_env_i,
                        m_act=None,
                        type=True,  # True表示landmark节点
                    )
                else:
                    self.task_graph[i].add_temporary_node(
                    anchor=anchor_i,
                    m_sem=m_sem_i,
                    m_env=m_env_i,
                    m_act=None,
                    type=True,  # True表示landmark节点
                )
            else:
                self.open_buffer[i].add_memory(
                    anchor_i,
                    m_env_i,
                    m_detail_i,
                )

            # ---- Task window 用于任务记忆的剪枝（per-batch）----
            # 连续TASK_WINDOW_ENTER个帧路由到任务记忆，则进入任务窗口
            # 连续TASK_WINDOW_EXIT个帧路由到开放记忆，则退出任务窗口
            if route == "task":
                self._open_consecutive_in_window[i] = 0
                self._task_consecutive[i] += 1

                if (not self._in_task_window[i]) and self._task_consecutive[i] >= TASK_WINDOW_ENTER:  # 进入任务窗口
                    self._in_task_window[i] = True
                    # window starts at the first frame of this consecutive-run
                    self._task_window_start_step[i] = frame_step - TASK_WINDOW_ENTER + 1
            else:  # route == "open"
                if self._in_task_window[i]:
                    # Allow short occlusion/noise: do NOT reset _task_consecutive until we confirm exit.
                    self._open_consecutive_in_window[i] += 1
                    if self._open_consecutive_in_window[i] >= TASK_WINDOW_EXIT:  # 退出任务窗口
                        window_start = self._task_window_start_step[i]
                        window_end = frame_step - TASK_WINDOW_EXIT
                        if window_start is not None and window_end >= window_start:
                            self.task_graph[i].prune(window_length=window_end - window_start + 1)

                        self._in_task_window[i] = False
                        self._open_consecutive_in_window[i] = 0
                        self._task_window_start_step[i] = None
                        self._task_consecutive[i] = 0
                else:
                    # Not in task window: open breaks the "N consecutive task" condition.
                    self._task_consecutive[i] = 0

        self._route_step += 1

        return None

    def retrieve_memory(
        self,
        top_k: int = 4,
        w_env: float = 0.6,
        w_sem: float = 0.4,
    ) -> torch.Tensor:
        wm = self.working_memory
        if wm is None or wm.M_wsem is None:
            raise ValueError("Working memory is empty; cannot retrieve.")
        
        device = wm.M_wsem.device
        dtype = wm.M_wsem.dtype
        q_sem = wm.M_wsem
        B, n_sem, D = q_sem.shape
        q_env = F.normalize(wm.M_wenv.mean(dim=1), p=2, dim=-1)  # [B, D]
        if q_env.shape[0] != B:
            raise ValueError(f"Working memory env batch size mismatch: q_env.shape[0] = {q_env.shape[0]} vs q_sem.shape[0] = {B}")

        if not hasattr(self, "_mem_retriever_initialized") or not self._mem_retriever_initialized:
            self._mem_cross_attn = nn.MultiheadAttention(
                embed_dim=D,
                num_heads=4,
                batch_first=True,
            ).to(device=device, dtype=dtype)
            self._mem_retriever_initialized = True
            self._ln_q = nn.LayerNorm(D).to(device=device, dtype=dtype)
            self._ln_kv = nn.LayerNorm(D).to(device=device, dtype=dtype)
            # Gate maps concat([q, ctx]) -> gate in [0,1] per hidden dim
            self._gate_proj = nn.Linear(2 * D, D).to(device=device, dtype=dtype)

        mem_tokens_per_batch: list[torch.Tensor] = []   # 储存一个batch里所有样本的记忆token
        for i in range(B):
            '''给task_memory的node打分'''
            node_scores: list[tuple[float, int]] = []
            for node_id, node in enumerate(self.task_graph[i].nodes):
                if node is None or len(node.M_sem) == 0:
                    continue
                
                node_sem_t = node.M_sem[-1]
                if not isinstance(node_sem_t, torch.Tensor):
                    continue
                # node_sem_t is expected ~ [1, n_sem, D]
                if node_sem_t.dim() == 3:
                    node_sem_vec = node_sem_t.mean(dim=1)  # [1, D]
                elif node_sem_t.dim() == 2:
                    node_sem_vec = node_sem_t  # [1, D] or [D,?] (unlikely)
                else:
                    node_sem_vec = node_sem_t.unsqueeze(0)
                node_sem_vec = F.normalize(node_sem_vec, p=2, dim=-1).squeeze(0)  # [D]

                q_sem_vec = F.normalize(q_sem[i].mean(dim=0), p=2, dim=-1)  # [D]
                sem_sim = float(torch.dot(q_sem_vec, node_sem_vec).item())

                env_sim = 0.0
                if q_env is not None and len(node.M_env) > 0:
                    node_env_t = node.M_env[-1]
                    if isinstance(node_env_t, torch.Tensor):
                        node_env_vec = node_env_t.mean(dim=1)  # [1,D]
                        node_env_vec = F.normalize(node_env_vec, p=2, dim=-1).squeeze(0)  # [D]
                        env_sim = float(torch.sum(q_env[i] * node_env_vec).item())

                score = w_env * env_sim + w_sem * sem_sim

                node_scores.append((score, node_id))

            if len(node_scores) == 0:
                mem_tokens_per_batch.append(torch.zeros(0, D, device=device, dtype=dtype))
                continue

            node_scores.sort(key=lambda x: x[0], reverse=True)
            k = min(int(top_k), len(node_scores))
            topk_node_ids = [node_id for _, node_id in node_scores[:k]]

            # Collect semantic tokens as K/V (flatten node tokens into a single sequence)
            toks: list[torch.Tensor] = []   # 储存topk node的语义记忆
            for node_id in topk_node_ids:
                node = self.task_graph[i].nodes[node_id]
                node_sem_t = node.M_sem[-1]
                if not isinstance(node_sem_t, torch.Tensor):
                    continue
                node_tokens = node_sem_t.squeeze(0) # [n_sem, D]
                if node_tokens.dim() != 2 or node_tokens.shape[-1] != D:
                    continue
                toks.append(node_tokens.to(device=device, dtype=dtype))

            if len(toks) == 0:
                mem_tokens_per_batch.append(torch.zeros(0, D, device=device, dtype=dtype))
            else:
                mem_tokens_per_batch.append(torch.cat(toks, dim=0))  # [L_mem_i, D]

        # If no batch has any memory tokens, return original semantic tokens
        max_L = max(t.shape[0] for t in mem_tokens_per_batch)
        if max_L == 0:
            return q_sem

        # Pad to [B, max_L, D] with key_padding_mask
        mem_kv = torch.zeros(B, max_L, D, device=device, dtype=dtype)
        key_padding_mask = torch.ones(B, max_L, device=device, dtype=torch.bool)  # True = pad
        for i in range(B):
            L_i = mem_tokens_per_batch[i].shape[0]
            if L_i > 0:
                mem_kv[i, :L_i] = mem_tokens_per_batch[i]
                key_padding_mask[i, :L_i] = False

        # ---------- Cross-attention + gating fusion ----------
        q_norm = self._ln_q(q_sem)
        kv_norm = self._ln_kv(mem_kv)

        ctx, _ = self._mem_cross_attn(
            query=q_norm,           # [B, n_sem, D]
            key=kv_norm,            # [B, L, D]
            value=kv_norm,          # [B, L, D]
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )  # [B, n_sem, D]

        # Token-wise gate: keep q_sem as the base, inject memory context selectively.
        gate = torch.sigmoid(self._gate_proj(torch.cat([q_sem, ctx], dim=-1)))  # [B, n_sem, D]
        fused_sem = q_sem + gate * ctx  # [B, n_sem, D]

        return fused_sem
            