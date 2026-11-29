"""
mm_lite.py —— 教程用的「轻量版 MiniMind」

为什么需要它？
  MiniMind 官方仓库的 model/model_minimind.py 依赖 transformers（PretrainedConfig、PreTrainedModel、
  GenerationMixin、ACT2FN、MoeCausalLMOutputWithPast），dataset/lm_dataset.py 依赖 datasets。
  为了让教程笔记本只装 torch + matplotlib + tokenizers 就能在 CPU 上跑，这里把官方代码
  **原样抄过来**，只把这几个 transformers 基类换成等价的极简实现。网络结构、初始化以外的计算逻辑
  与官方 commit 96de8920 完全一致（逐行对照见第 1 章）。

  如果你已经装好了官方 requirements（transformers / datasets），笔记本会优先 import 官方代码。

对照的官方版本：jingyaogong/minimind @ 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98 (2026-11-26)
"""
import math, json, os, random
from dataclasses import dataclass
from typing import Optional
import torch, torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# transformers 基类的极简替身
# ---------------------------------------------------------------------------
ACT2FN = {"silu": nn.SiLU(), "gelu": nn.GELU(), "relu": nn.ReLU()}


class PretrainedConfig:
    """替身：官方 PretrainedConfig 会处理一大堆通用字段，这里只保留把 kwargs 存下来的行为。"""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


@dataclass
class MoeCausalLMOutputWithPast:
    loss: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    past_key_values: Optional[list] = None
    hidden_states: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# 以下与官方 model/model_minimind.py 一致
# ---------------------------------------------------------------------------
class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        self.rope_scaling = {
            "beta_fast": 32, "beta_slow": 1, "factor": 16,
            "original_max_position_embeddings": 2048, "attention_factor": 1.0, "type": "yarn"
        } if self.inference_rope_scaling else None
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)


def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None:
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))


class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv


class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1:
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
                topk_weight = top1 - top1.detach() + 1.0
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)


class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value


class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        presents = []
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(hidden_states, position_embeddings, past_key_value=past_key_value,
                                           use_cache=use_cache, attention_mask=attention_mask)
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        return hidden_states, presents, aux_loss


class MiniMindForCausalLM(nn.Module):
    """官方继承 PreTrainedModel + GenerationMixin；这里用 nn.Module。
    post_init() 在官方里会按 HF 规则初始化权重（normal std=0.02），这里用 _init_weights 模拟。"""
    config_class = MiniMindConfig

    def __init__(self, config: MiniMindConfig = None):
        super().__init__()
        self.config = config or MiniMindConfig()
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)

    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
        kwargs.pop("pad_token_id", None)
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if do_sample and top_k > 0:
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if do_sample and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        return input_ids


# ---------------------------------------------------------------------------
# Tokenizer：用 `tokenizers` 读官方 model/tokenizer.json，并手写 chat template
# ---------------------------------------------------------------------------
class _Enc(dict):
    """模仿 HF BatchEncoding：既能 enc.input_ids 也能 enc['input_ids']"""
    __getattr__ = dict.__getitem__


class MiniTokenizer:
    """模仿 transformers.PreTrainedTokenizerFast 中 MiniMind 用到的那几个接口。"""
    def __init__(self, path=os.path.join(HERE, "tokenizer.json")):
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(path)
        self.pad_token, self.bos_token, self.eos_token = "<|endoftext|>", "<|im_start|>", "<|im_end|>"
        self.pad_token_id = self.tk.token_to_id(self.pad_token)   # 0
        self.bos_token_id = self.tk.token_to_id(self.bos_token)   # 1
        self.eos_token_id = self.tk.token_to_id(self.eos_token)   # 2
        self.vocab_size = self.tk.get_vocab_size()

    def __len__(self): return self.vocab_size

    def __call__(self, text, add_special_tokens=False, max_length=None, truncation=False, padding=False):
        ids = self.tk.encode(text, add_special_tokens=False).ids
        if truncation and max_length: ids = ids[:max_length]
        if padding == 'max_length' and max_length: ids = ids + [self.pad_token_id] * (max_length - len(ids))
        return _Enc(input_ids=ids, attention_mask=[int(i != self.pad_token_id) for i in ids])

    def encode(self, text): return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens=False):
        if torch.is_tensor(ids): ids = ids.tolist()
        return self.tk.decode(ids, skip_special_tokens=skip_special_tokens)

    def batch_decode(self, batch, skip_special_tokens=False):
        return [self.decode(x, skip_special_tokens) for x in batch]

    def convert_ids_to_tokens(self, ids): return [self.tk.id_to_token(i) for i in ids]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, open_thinking=False, tools=None):
        """官方 tokenizer_config.json 里 jinja 模板的「无 tools 分支」的 Python 等价实现。"""
        assert tools is None, "教程版不实现 tools 分支，完整模板见 minimind/model/tokenizer_config.json"
        out = ""
        for i, m in enumerate(messages):
            role, content = m["role"], (m.get("content") or "")
            if role == "system" and i == 0:
                out += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role in ("user", "system"):
                out += f"<|im_start|>{role}\n{content}<|im_end|>\n"
            elif role == "assistant":
                reasoning = m.get("reasoning_content") or ""
                if not reasoning and "</think>" in content:
                    reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = content.split("</think>")[-1].lstrip("\n")
                out += f"<|im_start|>assistant\n<think>\n{reasoning.strip(chr(10))}\n</think>\n\n{content.lstrip(chr(10))}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + ("<think>\n" if open_thinking else "<think>\n\n</think>\n\n")
        return self.encode(out) if tokenize else out


# ---------------------------------------------------------------------------
# 训练工具：官方 trainer/trainer_utils.py 的 get_lr
# ---------------------------------------------------------------------------
def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))


# ---------------------------------------------------------------------------
# 教程用的玩具配置与 checkpoint 路径（全部章节共用，一章的输出是下一章的输入）
# ---------------------------------------------------------------------------
CKPT_DIR = os.path.join(HERE, "toy_ckpt")
DATA_DIR = os.path.join(HERE, "toy_data")


def toy_config(**kw):
    """CPU 上几分钟能训完的迷你 MiniMind：hidden 128、4 层、4 个 Q 头 / 2 个 KV 头，约 1.7M 参数（其中 0.8M 是词表 embedding）。
    结构与官方 768×8 完全相同，只是更窄更浅。"""
    base = dict(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=512, dropout=0.0)
    base.update(kw)
    return MiniMindConfig(**base)


def load_toy(stage, config=None):
    """读取某个阶段（pretrain / full_sft / dpo ...）的玩具权重；不存在就返回随机初始化模型并提示。"""
    config = config or toy_config()
    model = MiniMindForCausalLM(config)
    path = os.path.join(CKPT_DIR, f"{stage}_toy.pth")
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
        print(f"已加载 {path}")
    else:
        print(f"[提示] 没找到 {path}，使用随机初始化。请先按顺序运行前面的章节。")
    return model


def save_toy(model, stage):
    os.makedirs(CKPT_DIR, exist_ok=True)
    path = os.path.join(CKPT_DIR, f"{stage}_toy.pth")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    print(f"已保存 {path}")


# ---------------------------------------------------------------------------
# 玩具数据：一位数加法世界（可验证奖励，后面 RL 章节要用）
# ---------------------------------------------------------------------------
def make_toy_data(seed=0):
    rng = random.Random(seed)
    os.makedirs(DATA_DIR, exist_ok=True)
    pairs = [(a, b) for a in range(10) for b in range(10)]
    # 预训练语料：纯文本，格式与官方 pretrain_t2t.jsonl 一样 {"text": ...}
    templates = ["{a}加{b}等于{c}。", "{a}+{b}={c}", "如果有{a}个苹果，又拿来{b}个，一共是{c}个。",
                 "计算{a}+{b}，结果是{c}。", "{b}加{a}的和是{c}。"]
    pre = []
    for _ in range(3000):
        a, b = rng.choice(pairs)
        n = rng.randint(1, 3)
        txt = "".join(rng.choice(templates).format(a=a, b=b, c=a + b) for _ in range(n))
        pre.append({"text": txt})
    # SFT 对话：格式与官方 sft_t2t.jsonl 一样 {"conversations": [...]}
    sft = []
    for a, b in pairs:
        for q in [f"{a}+{b}等于多少？", f"请计算{a}加{b}", f"{a}+{b}=?"]:
            sft.append({"conversations": [{"role": "user", "content": q},
                                          {"role": "assistant", "content": f"{a}+{b}={a + b}"}]})
    rng.shuffle(sft)
    # DPO 偏好对：格式与官方 dpo.jsonl 一样 {"chosen": [...], "rejected": [...]}
    dpo = []
    for a, b in pairs:
        wrong = a + b + rng.choice([-2, -1, 1, 2])
        q = f"{a}+{b}等于多少？"
        dpo.append({"chosen": [{"role": "user", "content": q}, {"role": "assistant", "content": f"{a}+{b}={a + b}"}],
                    "rejected": [{"role": "user", "content": q}, {"role": "assistant", "content": f"{a}+{b}={wrong}"}]})
    # RLAIF prompt：与 SFT 同格式，最后一个 assistant 留空
    rl = [{"conversations": [{"role": "user", "content": f"{a}+{b}等于多少？"}, {"role": "assistant", "content": ""}]}
          for a, b in pairs]
    # LoRA 新任务：减法（基座模型没见过）
    lora = []
    for a in range(10):
        for b in range(a + 1):
            for q in [f"{a}-{b}等于多少？", f"请计算{a}减{b}"]:
                lora.append({"conversations": [{"role": "user", "content": q},
                                               {"role": "assistant", "content": f"{a}-{b}={a - b}"}]})
    for name, rows in [("pretrain_toy", pre), ("sft_toy", sft), ("dpo_toy", dpo), ("rlaif_toy", rl), ("lora_sub_toy", lora)]:
        with open(os.path.join(DATA_DIR, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {k: len(v) for k, v in [("pretrain", pre), ("sft", sft), ("dpo", dpo), ("rlaif", rl), ("lora", lora)]}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def setup_plot():
    """matplotlib 中文字体：尽量找系统里能显示中文的字体，找不到就用英文标题也没关系。"""
    import matplotlib, logging, warnings
    from matplotlib import font_manager
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=".*[Gg]lyph.*")
    cands = ["Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "SimHei",
             "Microsoft YaHei", "PingFang SC", "Heiti SC", "Source Han Sans SC", "Arial Unicode MS"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    for c in cands:
        if c in have:
            matplotlib.rcParams["font.sans-serif"] = [c]
            break
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 100


# ---------------------------------------------------------------------------
# 评测：一位数四则运算问答的严格正确率（算式和结果都要对）
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_acc(model, tok, op="+", n_print=0, template="{a}{op}{b}等于多少？"):
    was_training = model.training
    model.eval(); ok = tot = 0; shown = []
    for a in range(10):
        for b in range(10):
            if op == "-" and b > a: continue
            c = a + b if op == "+" else a - b
            p = tok.apply_chat_template([{"role": "user", "content": template.format(a=a, b=b, op=op)}], add_generation_prompt=True)
            ids = torch.tensor([tok(p).input_ids])
            out = tok.decode(model.generate(ids, max_new_tokens=10, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True)
            ok += int(out.strip() == f"{a}{op}{b}={c}"); tot += 1
            if len(shown) < n_print: shown.append((template.format(a=a, b=b, op=op), out))
    if was_training: model.train()
    for q, o in shown: print(f"   Q: {q}  A: {o!r}")
    return ok / tot
