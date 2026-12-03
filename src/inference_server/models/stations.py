"""One layer's decode step as named stations: the code the CUDA decode forward runs (fused kernels on, Triton MoE
path), each station declaring the context entries it reads and writes, so a stretch of them can be captured, searched
and swapped as one region (`models/regions/`). `PREFILL` (names starting "p_") is the same for a CUDA prefill wave
(FlashInfer attention, the experts as `qwen3_moe.moe_cuda`); a prefill wave runs through it only while a prefill
stretch is overridden or captured, the module path (the same code) otherwise. The CPU path does not run through here.

Context entries: activations ("h", "x", "q", ...), step inputs (`STEP`: rotary tables and the per-step K/V indices,
`paged_kv_cache.step_inputs`), the layer's K/V pool ("k_cache", "v_cache", written in place), the layer's weights
(`layer_weights`, "w.*") and its shapes ("cfg", `layer_config`)."""

from __future__ import annotations

import functools
import importlib
import pkgutil
import types
from dataclasses import dataclass, replace
from typing import Callable

import torch
import torch.nn.functional as F

from inference_server.models import fused, qwen3_moe, region_capture
from inference_server.models.paged_kv_cache import write_token


@dataclass(frozen=True)
class Station:
    name: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    fn: Callable[[dict], dict]          # fn(ctx) -> {name: tensor} for its writes


@dataclass(frozen=True)
class LayerConfig:
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    scale: float
    eps: float                          # every norm of the layer (one rms_norm_eps in the HF config)
    num_experts: int
    top_k: int
    norm_topk_prob: bool


STEP = ("cos", "sin", "block_tables", "kv_rows", "kv_block", "kv_slot", "attn_block_tables", "attn_seq_lens")
LIVE = ("h", "k_cache", "v_cache")      # what outlives a layer's stations: the residual stream and the K/V pool
IN_PLACE = ("k_cache", "v_cache", "y")  # written in place by a station that reads them; an override returns the same tensors
DISCRETE = ("sorted_ids", "expert_ids", "tok")   # a discrete choice: a reference station takes it from ctx["pinned"]
OPAQUE = ("paged_ctx",)                 # neither a tensor nor a constant: a region cannot read it
GATHERED = {"w.gate_up": "expert_ids", "w.gate_up_scale": "expert_ids", "w.down": "expert_ids",
            "w.down_scale": "expert_ids"}   # a weight read only at the first-axis rows the named entry holds


def _input_norm(c):
    return {"x": fused.rmsnorm(c["h"], c["w.input_norm"], c["cfg"].eps)}


def _qkv(c):
    cfg = c["cfg"]
    qd, kd = cfg.num_q_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim
    q, k, v = F.linear(c["x"], c["w.qkv"]).split([qd, kd, kd], dim=-1)
    return {"q": q, "k": k, "v": v}


def _qk_norm_rope(c):
    """q, k [B, 1, H*D] -> head-wise RMSNorm then rotary, as [B, H, 1, D]."""
    cfg, q, k = c["cfg"], c["q"], c["k"]
    B, S = q.shape[:2]
    q = fused.rmsnorm_rope(q.view(B, S, cfg.num_q_heads, cfg.head_dim), c["w.q_norm"], c["cos"], c["sin"], cfg.eps)
    k = fused.rmsnorm_rope(k.view(B, S, cfg.num_kv_heads, cfg.head_dim), c["w.k_norm"], c["cos"], c["sin"], cfg.eps)
    return {"q": q.transpose(1, 2), "k": k.transpose(1, 2)}


def _kv_append(c):
    cfg, v = c["cfg"], c["v"]
    B, S = v.shape[:2]
    v = v.view(B, S, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
    pool = types.SimpleNamespace(k=c["k_cache"], v=c["v_cache"])
    write_token(pool, c["block_tables"], c["kv_rows"], c["kv_block"], c["kv_slot"], c["k"], v)
    return {"k_cache": c["k_cache"], "v_cache": c["v_cache"]}


def _attention(c):
    from inference_server.models.paged_attention_kernel import paged_decode_attention
    return {"attn": paged_decode_attention(c["q"].squeeze(2), c["k_cache"], c["v_cache"], c["attn_block_tables"],
                                           c["attn_seq_lens"], scale=c["cfg"].scale)}


def _o_proj(c):
    attn = c["attn"]
    return {"a": F.linear(attn.reshape(attn.shape[0], 1, -1), c["w.o_proj"])}


def _add_norm(c):
    h, n = fused.add_rmsnorm(c["h"], c["a"], c["w.post_norm"], c["cfg"].eps)
    return {"h": h, "n": n}


def _router(c):
    n = c["n"]
    return {"logits": F.linear(n.reshape(-1, n.shape[-1]), c["w.router"])}


def _route(c):
    """The routing, and the down GEMM's fp32 accumulator "y" zeroed by the same launch."""
    from inference_server.models import moe_kernel
    cfg, logits = c["cfg"], c["logits"]
    T = logits.shape[0]
    y = torch.empty(T, c["n"].shape[-1], dtype=torch.float32, device=logits.device)
    router = moe_kernel.route_fused if T <= qwen3_moe.ROUTE_FUSED_MAX_TOKENS else moe_kernel.route_multi
    sorted_ids, expert_ids, tok, pair_w = router(logits, cfg.num_experts, cfg.top_k, cfg.norm_topk_prob,
                                                 qwen3_moe.moe_block_m(T * cfg.top_k), out=y)
    return {"sorted_ids": sorted_ids, "expert_ids": expert_ids, "tok": tok, "pair_w": pair_w, "y": y}


def _a8(w_scale, pairs: int) -> bool:
    """fp8 activations too (W8A8) from MOE_A8_MIN_PAIRS pairs, with fp8 weights."""
    return w_scale is not None and pairs >= qwen3_moe.MOE_A8_MIN_PAIRS


def _gate_up(c):
    from inference_server.models import moe_kernel
    n = c["n"]
    flat, M = n.reshape(-1, n.shape[-1]), c["tok"].numel()
    a, sa = moe_kernel.quant_rows(flat) if _a8(c["w.gate_up_scale"], M) else (flat, None)
    return {"hgu": moe_kernel.moe_gemm(a, c["tok"], c["w.gate_up"], c["sorted_ids"], c["expert_ids"], M,
                                       block_m=qwen3_moe.moe_block_m(M), w_scale=c["w.gate_up_scale"], a_scale=sa)}


def _silu_mul(c):
    return {"act": fused.silu_mul(c["hgu"])}


def _down(c):
    """The down GEMM scattering each pair's weighted row into its token's fp32 output row ("y", zeroed by route)."""
    from inference_server.models import moe_kernel
    act, M, out = c["act"], c["tok"].numel(), c["y"]
    act, sact = moe_kernel.quant_rows(act) if _a8(c["w.down_scale"], M) else (act, None)
    moe_kernel.moe_gemm_scatter(act, c["w.down"], c["sorted_ids"], c["expert_ids"], M, c["tok"], c["pair_w"], out,
                                block_m=qwen3_moe.moe_block_m(M), w_scale=c["w.down_scale"], a_scale=sact)
    return {"y": out}


def _residual(c):
    return {"h": fused.add_cast(c["h"], c["y"])}


DECODE: tuple[Station, ...] = (
    Station("input_norm", ("h", "w.input_norm", "cfg"), ("x",), _input_norm),
    Station("qkv", ("x", "w.qkv", "cfg"), ("q", "k", "v"), _qkv),
    Station("qk_norm_rope", ("q", "k", "cos", "sin", "w.q_norm", "w.k_norm", "cfg"), ("q", "k"), _qk_norm_rope),
    Station("kv_append", ("k", "v", "k_cache", "v_cache", "block_tables", "kv_rows", "kv_block", "kv_slot", "cfg"),
            ("k_cache", "v_cache"), _kv_append),
    Station("attention", ("q", "k_cache", "v_cache", "attn_block_tables", "attn_seq_lens", "cfg"), ("attn",),
            _attention),
    Station("o_proj", ("attn", "w.o_proj"), ("a",), _o_proj),
    Station("add_norm", ("h", "a", "w.post_norm", "cfg"), ("h", "n"), _add_norm),
    Station("router", ("n", "w.router"), ("logits",), _router),
    Station("route", ("logits", "n", "cfg"), ("sorted_ids", "expert_ids", "tok", "pair_w", "y"), _route),
    Station("gate_up", ("n", "tok", "sorted_ids", "expert_ids", "w.gate_up", "w.gate_up_scale", "cfg"), ("hgu",),
            _gate_up),
    Station("silu_mul", ("hgu",), ("act",), _silu_mul),
    Station("down", ("act", "sorted_ids", "expert_ids", "tok", "pair_w", "y", "w.down", "w.down_scale", "cfg"),
            ("y",), _down),
    Station("residual", ("h", "y"), ("h",), _residual),
)


# --- prefill: a CUDA prefill wave (padded or packed) as stations ---

FI = ("fi_qo_indptr", "fi_kv_indptr", "fi_kv_indices", "fi_last_page_len", "fi_tokens")   # prefill_flashinfer.wave


def _p_kv_store(c):
    """The wave's K/V appended to the pool through the backend's context (in place), and the wave's attention inputs
    (made once per wave)."""
    from inference_server.models import prefill_flashinfer
    cfg, v = c["cfg"], c["v"]
    B, S = v.shape[:2]
    ctx = c["paged_ctx"]
    ctx.append(c["layer"], c["k"], v.view(B, S, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2))
    return {"k_cache": c["k_cache"], "v_cache": c["v_cache"], **prefill_flashinfer.wave(ctx, c["q"])}


def _p_attention(c):
    from inference_server.models import prefill_flashinfer
    return {"attn": prefill_flashinfer.attend(c["q"], c["k_cache"], c["v_cache"], *(c[n] for n in FI[:4]),
                                              c["fi_tokens"], c["cfg"].scale)}


def _p_o_proj(c):
    attn = c["attn"]
    return {"a": F.linear(attn.reshape(attn.shape[0], attn.shape[1], -1), c["w.o_proj"])}


def _p_moe(c):
    """Router, experts and the residual add (Qwen3SparseMoE.forward with `residual`); only the real tokens of a padded
    wave are routed."""
    cfg, n, h, tokens = c["cfg"], c["n"], c["h"], c["tokens"]
    B, S, H = n.shape
    flat = n.reshape(-1, H)

    def run(x, residual=None):
        return qwen3_moe.moe_cuda(x, F.linear(x, c["w.router"]), c["w.gate_up"], c["w.gate_up_scale"], c["w.down"],
                                  c["w.down_scale"], cfg.num_experts, cfg.top_k, cfg.norm_topk_prob, residual)
    if tokens is None:
        return {"h": run(flat, h).view(B, S, H)}
    y = run(flat[tokens])
    y = torch.zeros(flat.shape, dtype=y.dtype, device=y.device).index_copy_(0, tokens, y).view(B, S, H)
    return {"h": h + y.to(h.dtype)}


PREFILL: tuple[Station, ...] = (
    Station("p_input_norm", ("h", "w.input_norm", "cfg"), ("x",), _input_norm),
    Station("p_qkv", ("x", "w.qkv", "cfg"), ("q", "k", "v"), _qkv),
    Station("p_qk_norm_rope", ("q", "k", "cos", "sin", "w.q_norm", "w.k_norm", "cfg"), ("q", "k"), _qk_norm_rope),
    Station("p_kv_store", ("q", "k", "v", "k_cache", "v_cache", "paged_ctx", "layer", "cfg"),
            ("k_cache", "v_cache", *FI), _p_kv_store),
    Station("p_attention", ("q", "k_cache", "v_cache", *FI, "cfg"), ("attn",), _p_attention),
    Station("p_o_proj", ("attn", "w.o_proj"), ("a",), _p_o_proj),
    Station("p_add_norm", ("h", "a", "w.post_norm", "cfg"), ("h", "n"), _add_norm),
    Station("p_moe", ("n", "h", "tokens", "w.router", "w.gate_up", "w.gate_up_scale", "w.down", "w.down_scale", "cfg"),
            ("h",), _p_moe),
)


def stations_of(name: str) -> tuple[Station, ...]:
    """The station set a station name belongs to: PREFILL for "p_" names, DECODE otherwise."""
    return PREFILL if name.startswith("p_") else DECODE


def _weights(layer) -> dict:
    attn, mlp = layer.self_attn, layer.mlp
    gu, gu_s = mlp.experts.weights("gate_up_proj")
    dn, dn_s = mlp.experts.weights("down_proj")
    return {"w.input_norm": layer.input_layernorm.weight, "w.qkv": attn.qkv_weight, "w.q_norm": attn.q_norm.weight,
            "w.k_norm": attn.k_norm.weight, "w.o_proj": attn.o_proj.weight,
            "w.post_norm": layer.post_attention_layernorm.weight, "w.router": mlp.gate.weight,
            "w.gate_up": gu, "w.gate_up_scale": gu_s, "w.down": dn, "w.down_scale": dn_s}


def layer_weights(model, layer_index: int) -> dict:
    """The "w.*" entries of one loaded layer (QKV fused, experts as loaded: fp8 with scales or bf16 with None)."""
    return _weights(_layers(model)[layer_index])


def layer_config(model) -> LayerConfig:
    layer = _layers(model)[0]
    attn, mlp = layer.self_attn, layer.mlp
    return LayerConfig(attn.num_q_heads, attn.num_kv_heads, attn.head_dim, attn.scale, layer.input_layernorm.eps,
                       mlp.experts.num_experts, mlp.top_k, mlp.norm_topk_prob)


def _layers(model):
    return getattr(model, "model", model).layers     # Qwen3MoeForCausalLM or Qwen3MoeModel


def applies(model, h: torch.Tensor, paged_ctx) -> bool:
    """Whether this forward is a decode step the stations run: a decode context, one token per row, the fused kernels
    on, QKV fused and the Triton MoE path."""
    layer = model.layers[0]
    return (hasattr(paged_ctx, "step_inputs") and not getattr(paged_ctx, "is_prefill", False) and h.shape[1] == 1
            and fused._on(h) and hasattr(layer.self_attn, "qkv_weight")
            and h.shape[0] * layer.mlp.top_k <= qwen3_moe.MOE_KERNEL_MAX_ROWS)


def forward(model, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, paged_ctx) -> torch.Tensor:
    """Every layer of `model` (a Qwen3MoeModel) through the resolved plan; the residual stream out."""
    step = {"cos": cos, "sin": sin, "cfg": layer_config(model), **paged_ctx.step_inputs()}
    steps = plan_b() if VARIANT == "b" else plan()
    cap = region_capture.active()
    for i, layer in enumerate(model.layers):
        pool = paged_ctx.pools[i]
        c = {**step, **_weights(layer), "h": h, "k_cache": pool.k, "v_cache": pool.v}
        for _, _, run in (cap.steps(steps, i) if cap is not None and not cap.prefill and cap.wants(i) else steps):
            c.update(run(c))
        h = c["h"]
    return h


def prefill_applies(model, h: torch.Tensor, paged_ctx) -> bool:
    """Whether this forward is a CUDA prefill wave the prefill stations run: eager (not a graph capture), FlashInfer
    attention, the fused kernels on and QKV fused, and a prefill stretch overridden or being captured."""
    layer = model.layers[0]
    if not (getattr(paged_ctx, "is_prefill", False) and hasattr(paged_ctx, "caches") and h.is_cuda and fused._on(h)
            and qwen3_moe.PREFILL_ATTN == "flashinfer" and hasattr(layer.self_attn, "qkv_weight")):
        return False
    cap = region_capture.active()
    return bool(_overrides_of(PREFILL)) or (cap is not None and cap.prefill)


def forward_prefill(model, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, paged_ctx) -> torch.Tensor:
    """Every layer of `model` through the resolved prefill plan; the residual stream out (before the final norm)."""
    step = {"cos": cos, "sin": sin, "cfg": layer_config(model), "tokens": getattr(paged_ctx, "tokens", None),
            "paged_ctx": paged_ctx}
    steps = plan_prefill()
    cap = region_capture.active()
    for i, layer in enumerate(model.layers):
        pool = paged_ctx.pools[i]
        c = {**step, **_weights(layer), "h": h, "k_cache": pool.k, "v_cache": pool.v, "layer": i}
        for _, _, run in (cap.steps(steps, i) if cap is not None and cap.prefill and cap.wants(i) else steps):
            c.update(run(c))
        h = c["h"]
    return h


def interface(stations: tuple[Station, ...], first: str, last: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """(inputs, writes, outputs) of a stretch: what it reads before writing, all it writes, and what of that a later
    station reads or outlives the layer (`LIVE`)."""
    names = [s.name for s in stations]
    if first not in names or last not in names or names.index(first) > names.index(last):
        raise ValueError(f"no stretch {first}..{last} in stations {names}")
    i, j = names.index(first), names.index(last) + 1
    inputs, written = [], []
    for s in stations[i:j]:
        inputs += [r for r in s.reads if r not in written and r not in inputs]
        written += [w for w in s.writes if w not in written]
    needed = {r for s in stations[j:] for r in s.reads} | set(LIVE)
    return tuple(inputs), tuple(written), tuple(w for w in written if w in needed)


def _guarded(key: tuple[str, str], fn: Callable, inputs, writes, outputs) -> Callable[[dict], dict]:
    """An override called with only its stretch's inputs; what it returns checked against the stretch's writes."""
    allowed, required = set(writes), set(outputs)

    def run(c):
        out = fn({k: c[k] for k in inputs})
        if not required <= out.keys() <= allowed:
            raise ValueError(f"override {key} returned {sorted(out)}; it must write {sorted(required)} and may write "
                             f"only {sorted(allowed)}")
        for k in IN_PLACE:
            if k in out and k in c and out[k] is not c[k]:
                raise ValueError(f"override {key}: {k} must be written in place")
        return out
    return run


def resolve(stations: tuple[Station, ...], overrides: dict) -> tuple[tuple[str, str, Callable[[dict], dict]], ...]:
    """What one layer runs, in order, as (first station, last station, function): each station's own, or an
    override's in place of its stretch."""
    names = [s.name for s in stations]
    spans = []
    for key, fn in overrides.items():
        first, last = key
        inputs, writes, outputs = interface(stations, first, last)
        spans.append((names.index(first), names.index(last), _guarded(key, fn, inputs, writes, outputs), key))
    spans.sort(key=lambda s: s[0])
    for a, b in zip(spans, spans[1:]):
        if b[0] <= a[1]:
            raise ValueError(f"overrides {a[3]} and {b[3]} overlap")
    own = [(s.name, s.name, s.fn) for s in stations]
    out, i = [], 0
    for start, end, run, key in spans:
        out += own[i:start] + [(*key, run)]
        i = end + 1
    return tuple(out + own[i:])


def overrides(package: str = "inference_server.models.regions") -> dict:
    """Every module's OVERRIDES in `package`, merged; one stretch may be overridden once."""
    found: dict = {}
    pkg = importlib.import_module(package)
    for m in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
        mod = importlib.import_module(f"{package}.{m.name}")
        for key, fn in getattr(mod, "OVERRIDES", {}).items():
            if tuple(key) in found:
                raise ValueError(f"stretch {tuple(key)} overridden twice (in {m.name})")
            found[tuple(key)] = fn
    return found


def _overrides_of(stations: tuple[Station, ...]) -> dict:
    """The overrides of models/regions/ whose stretch is in `stations`."""
    names = {s.name for s in stations}
    return {k: fn for k, fn in overrides().items() if k[0] in names}


@functools.lru_cache(maxsize=None)
def plan() -> tuple[tuple[str, str, Callable[[dict], dict]], ...]:
    """DECODE with the overrides of models/regions/, resolved at the first decode forward (the warmup before CUDA
    graphs are captured, so graphs bake it in) and never again."""
    return resolve(DECODE, _overrides_of(DECODE))


VARIANT = "a"         # the decode plan `forward` runs: "a" `plan()`, "b" `plan_b()` (step A/B, inference_server/step_ab.py)


@functools.lru_cache(maxsize=None)
def plan_b() -> tuple[tuple[str, str, Callable[[dict], dict]], ...]:
    """DECODE with the overrides of models/regions/ and then STEP_AB_OVERRIDE's, which replace any of the same
    stretch."""
    import os
    from inference_server import step_ab
    return resolve(DECODE, {**_overrides_of(DECODE), **step_ab.file_overrides(os.environ["STEP_AB_OVERRIDE"])})


@functools.lru_cache(maxsize=None)
def plan_prefill() -> tuple[tuple[str, str, Callable[[dict], dict]], ...]:
    """PREFILL with the overrides of models/regions/ that name prefill stations."""
    return resolve(PREFILL, _overrides_of(PREFILL))


def functional(stations: tuple[Station, ...] = DECODE) -> tuple[Station, ...]:
    """The stations as pure functions, for the lab: one that writes an entry in place gets a copy of it to write."""
    def pure(s: Station) -> Station:
        inplace = [n for n in s.writes if n in IN_PLACE and n in s.reads]
        if not inplace:
            return s
        return replace(s, fn=lambda c: s.fn({**c, **{n: c[n].clone() for n in inplace}}))
    return tuple(pure(s) for s in stations)


# --- the stations in torch, for the lab's reference (`reference`) and the CPU tests ---


def _ref_rmsnorm(x, w, eps):
    """Qwen3RMSNorm: normalised in fp32, cast back, then scaled."""
    x32 = x.float()
    return w * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _ref_rmsnorm_rope(x, w, cos, sin, eps):
    from inference_server.models.common import apply_rotary
    return apply_rotary(_ref_rmsnorm(x, w, eps), cos, sin, unsqueeze_dim=2)


def _ref_add_rmsnorm(h, a, w, eps):
    s = h + a
    return s, _ref_rmsnorm(s, w, eps)


def _ref_silu_mul(x):
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


def _ref_add_cast(h, y):
    return (h.float() + y.reshape(h.shape)).to(h.dtype)


def _ref_paged_decode_attention(q, k_pool, v_pool, block_tables, seq_lens, scale):
    """q [N, Hq, D] over each row's first seq_lens[r] cached positions -> [N, Hq, D]."""
    bs, out = k_pool.shape[2], []
    for r in range(q.shape[0]):
        L = int(seq_lens[r])
        blocks = block_tables[r, :(L + bs - 1) // bs].long()
        k = k_pool[blocks].permute(1, 0, 2, 3).flatten(1, 2)[:, :L].to(q.dtype)         # [Hkv, L, D]
        v = v_pool[blocks].permute(1, 0, 2, 3).flatten(1, 2)[:, :L].to(q.dtype)
        rep = q.shape[1] // k.shape[0]
        out.append(F.scaled_dot_product_attention(q[r][:, None], k.repeat_interleave(rep, 0),
                                                  v.repeat_interleave(rep, 0), scale=scale)[:, 0])
    return torch.stack(out)


def _ref_route(logits, num_experts, top_k, renorm, block_m, out=None):
    """moe_kernel.route_fused's outputs and layout: (sorted_ids: pair ids grouped by expert, each expert's run padded
    to `block_m` with M; expert_ids: each block's expert, num_experts past the end; tok, pair_w by pair id); `out`
    zeroed."""
    if out is not None:
        out.zero_()
    w, e = torch.topk(F.softmax(logits, dim=-1, dtype=torch.float), top_k, dim=-1)
    if renorm:
        w = w / w.sum(dim=-1, keepdim=True)
    M, dev = e.numel(), logits.device
    sorted_e, order = torch.sort(e.view(-1), stable=True)
    counts = torch.bincount(sorted_e, minlength=num_experts)
    padded = (counts + block_m - 1) // block_m * block_m
    pstart, starts = torch.cumsum(padded, 0) - padded, torch.cumsum(counts, 0) - counts
    n_blocks = (M + num_experts * (block_m - 1)) // block_m
    sorted_ids = torch.full((n_blocks * block_m,), M, dtype=torch.int32, device=dev)
    sorted_ids[pstart[sorted_e] + torch.arange(M, device=dev) - starts[sorted_e]] = order.to(torch.int32)
    block_starts = torch.arange(n_blocks, device=dev) * block_m
    expert_ids = torch.searchsorted(pstart, block_starts, right=True) - 1
    expert_ids = torch.where(block_starts < padded.sum(), expert_ids, num_experts).to(torch.int32)
    return sorted_ids, expert_ids, (torch.arange(M, device=dev) // top_k).to(torch.int32), w.reshape(-1).float()


def _ref_expert_rows(a, tok, w, sorted_ids, expert_ids, M, w_scale, a_scale):
    """Per expert used: (its pair ids, their rows of `a` times the dequantized weights' transpose, in fp32 or a's
    dtype if wider)."""
    assert a_scale is None, "the reference takes activations unquantized"
    bm = sorted_ids.numel() // expert_ids.numel()
    e = expert_ids.long().repeat_interleave(bm)
    p = sorted_ids.long()
    keep = (p < M) & (e < w.shape[0])
    p, e = p[keep], e[keep]
    dt = torch.promote_types(a.dtype, torch.float32)
    rows = (a[tok[p].long()] if tok is not None else a[p]).to(dt)
    for x in e.unique().tolist():
        m = e == x
        wx = w[x].to(dt) if w_scale is None else w[x].to(dt) * w_scale[x].to(dt)[:, None]
        yield p[m], rows[m] @ wx.T


def _ref_moe_gemm(a, tok, w, sorted_ids, expert_ids, M, block_m=16, w_scale=None, a_scale=None):
    """C [M, N]: each pair's row times its expert's weights, by pair id (moe_kernel.moe_gemm)."""
    c = torch.zeros(M, w.shape[1], dtype=a.dtype, device=a.device)
    for p, y in _ref_expert_rows(a, tok, w, sorted_ids, expert_ids, M, w_scale, a_scale):
        c[p] = y.to(c.dtype)
    return c


def _ref_moe_gemm_scatter(a, w, sorted_ids, expert_ids, M, tok, pair_w, out, block_m=16, w_scale=None,
                          a_scale=None):
    """out[tok[i]] += pair_w[i] * (a[i] @ w[expert(i)].T) (moe_kernel.moe_gemm_scatter)."""
    for p, y in _ref_expert_rows(a, None, w, sorted_ids, expert_ids, M, w_scale, a_scale):
        out.index_add_(0, tok[p].long(), (y * pair_w[p, None]).to(out.dtype))


def _r_input_norm(c):
    return {"x": _ref_rmsnorm(c["h"], c["w.input_norm"], c["cfg"].eps)}


def _r_qk_norm_rope(c):
    cfg, q, k = c["cfg"], c["q"], c["k"]
    B, S = q.shape[:2]
    q = _ref_rmsnorm_rope(q.view(B, S, cfg.num_q_heads, cfg.head_dim), c["w.q_norm"], c["cos"], c["sin"], cfg.eps)
    k = _ref_rmsnorm_rope(k.view(B, S, cfg.num_kv_heads, cfg.head_dim), c["w.k_norm"], c["cos"], c["sin"], cfg.eps)
    return {"q": q.transpose(1, 2), "k": k.transpose(1, 2)}


def _r_attention(c):
    return {"attn": _ref_paged_decode_attention(c["q"].squeeze(2), c["k_cache"], c["v_cache"],
                                                c["attn_block_tables"], c["attn_seq_lens"], c["cfg"].scale)}


def _r_add_norm(c):
    h, n = _ref_add_rmsnorm(c["h"], c["a"], c["w.post_norm"], c["cfg"].eps)
    return {"h": h, "n": n}


def _ref_pair_weights(logits, sorted_ids, expert_ids, tok, renorm: bool) -> torch.Tensor:
    """Each pair's fp32 softmax weight at the expert the layout sends it to, renormalized over its token's pairs when
    `renorm`."""
    M = tok.numel()
    block_m = sorted_ids.numel() // expert_ids.numel()
    slots = torch.nonzero(sorted_ids < M).view(-1)
    expert = torch.empty(M, dtype=torch.long, device=tok.device)
    expert[sorted_ids[slots].long()] = expert_ids[slots // block_m].long()
    t = tok.long()
    w = torch.softmax(logits.float(), dim=-1)[t, expert]
    if renorm:
        w = w / torch.zeros(logits.shape[0], device=w.device).index_add_(0, t, w)[t]
    return w


def _r_route(c):
    """The routing; with ctx["pinned"] (the `DISCRETE` entries), that choice and its weights."""
    cfg, logits = c["cfg"], c["logits"]
    if "pinned" in c:
        sorted_ids, expert_ids, tok = (c["pinned"][k] for k in DISCRETE)
        pair_w = _ref_pair_weights(logits, sorted_ids, expert_ids, tok, bool(cfg.norm_topk_prob))
    else:
        sorted_ids, expert_ids, tok, pair_w = _ref_route(logits, cfg.num_experts, cfg.top_k, cfg.norm_topk_prob,
                                                         qwen3_moe.moe_block_m(logits.shape[0] * cfg.top_k))
    y = torch.zeros(logits.shape[0], c["n"].shape[-1], dtype=torch.promote_types(c["n"].dtype, torch.float32),
                    device=logits.device)
    return {"sorted_ids": sorted_ids, "expert_ids": expert_ids, "tok": tok, "pair_w": pair_w, "y": y}


def _r_gate_up(c):
    n = c["n"]
    return {"hgu": _ref_moe_gemm(n.reshape(-1, n.shape[-1]), c["tok"], c["w.gate_up"], c["sorted_ids"],
                                 c["expert_ids"], c["tok"].numel(), w_scale=c["w.gate_up_scale"])}


def _r_silu_mul(c):
    return {"act": _ref_silu_mul(c["hgu"])}


def _r_down(c):
    act, M = c["act"], c["tok"].numel()
    out = c["y"].clone()
    _ref_moe_gemm_scatter(act, c["w.down"], c["sorted_ids"], c["expert_ids"], M, c["tok"], c["pair_w"], out,
                          w_scale=c["w.down_scale"])
    return {"y": out}


def _r_residual(c):
    return {"h": _ref_add_cast(c["h"], c["y"])}


def _ref_prefill_attention(q, k_pool, v_pool, qo_indptr, kv_indptr, kv_indices, last, tokens, scale):
    """prefill_flashinfer.attend in torch: each row's suffix queries over its prefix and suffix keys, causal with the
    queries at the end; [B, S, Hq, D], padding rows zero."""
    B, Hq, S, D = q.shape
    bs = k_pool.shape[2]
    qp = q.permute(0, 2, 1, 3).reshape(B * S, Hq, D)
    qr = qp[tokens] if tokens is not None else qp
    out = torch.zeros_like(qr)
    qo, kvp, lst, idx = qo_indptr.tolist(), kv_indptr.tolist(), last.tolist(), kv_indices.long()
    for r in range(len(qo) - 1):
        n, L = qo[r + 1] - qo[r], (kvp[r + 1] - kvp[r] - 1) * bs + lst[r]
        if n == 0:
            continue
        blocks = idx[kvp[r]:kvp[r + 1]]
        k = k_pool[blocks].permute(1, 0, 2, 3).flatten(1, 2)[:, :L].to(q.dtype)         # [Hkv, L, D]
        v = v_pool[blocks].permute(1, 0, 2, 3).flatten(1, 2)[:, :L].to(q.dtype)
        rep = Hq // k.shape[0]
        mask = torch.arange(L, device=q.device)[None, :] <= (L - n + torch.arange(n, device=q.device))[:, None]
        o = F.scaled_dot_product_attention(qr[qo[r]:qo[r + 1]].transpose(0, 1), k.repeat_interleave(rep, 0),
                                           v.repeat_interleave(rep, 0), attn_mask=mask, scale=scale)
        out[qo[r]:qo[r + 1]] = o.transpose(0, 1)
    if tokens is None:
        return out.view(B, S, Hq, D)
    return torch.zeros(B * S, Hq, D, dtype=out.dtype, device=out.device).index_copy_(0, tokens, out).view(B, S, Hq, D)


def _picks(x, w_router, cfg) -> torch.Tensor:
    """[T, top_k] the experts the engine's routing picks for rows `x`: bf16 logits through its own routing kernel at
    this size (an fp32 reference could break a near tie the other way)."""
    from inference_server.models import moe_kernel
    logits = F.linear(x.to(torch.bfloat16), w_router.to(torch.bfloat16))
    T, k, E = x.shape[0], cfg.top_k, cfg.num_experts
    M = T * k
    e = torch.empty(M, dtype=torch.long, device=x.device)
    if M <= qwen3_moe.MOE_KERNEL_MAX_ROWS:
        router = moe_kernel.route_fused if T <= qwen3_moe.ROUTE_FUSED_MAX_TOKENS else moe_kernel.route_multi
        bm = qwen3_moe.moe_block_m(M)
        out = torch.empty(T, x.shape[1], dtype=torch.float32, device=x.device)
        sorted_ids, expert_ids, _, _ = router(logits, E, k, cfg.norm_topk_prob, bm, out=out)
        be, pid = expert_ids.long().repeat_interleave(bm), sorted_ids.long()
        keep = (pid < M) & (be < E)
        e[pid[keep]] = be[keep]
    else:
        sorted_ids, offs, _, _ = moe_kernel.route_dense(logits, E, k, cfg.norm_topk_prob)
        e[sorted_ids.long()] = torch.searchsorted(offs.long(), torch.arange(M, device=x.device), right=True)
    return e.view(T, k)


def _r_p_moe(c):
    """The experts in the inputs' dtype (fp32 in the lab's reference) at the experts the engine picks, each pair's
    weight the softmax of the full-precision logits there; fp8 weights dequantized by their scales."""
    cfg, n, h, tokens = c["cfg"], c["n"], c["h"], c["tokens"]
    B, S, H = n.shape
    flat = n.reshape(-1, H)
    x = flat[tokens] if tokens is not None else flat
    dt = torch.promote_types(x.dtype, torch.float32)
    e = _picks(x, c["w.router"], cfg)
    p = torch.softmax(F.linear(x.to(dt), c["w.router"].to(dt)), -1).gather(1, e)
    if cfg.norm_topk_prob:
        p = p / p.sum(-1, keepdim=True)
    y = torch.zeros(x.shape, dtype=dt, device=x.device)
    for ex in e.unique().tolist():
        r, slot = (e == ex).nonzero(as_tuple=True)
        wgu, wdn = c["w.gate_up"][ex].to(dt), c["w.down"][ex].to(dt)
        if c["w.gate_up_scale"] is not None:
            wgu = wgu * c["w.gate_up_scale"][ex].to(dt)[:, None]
            wdn = wdn * c["w.down_scale"][ex].to(dt)[:, None]
        gate, up = (x[r].to(dt) @ wgu.T).chunk(2, dim=-1)
        y.index_add_(0, r, ((F.silu(gate) * up) @ wdn.T) * p[r, slot][:, None])
    if tokens is not None:
        y = torch.zeros(flat.shape, dtype=dt, device=x.device).index_copy_(0, tokens, y)
    return {"h": h.to(dt) + y.view(B, S, H)}


def _r_p_attention(c):
    return {"attn": _ref_prefill_attention(c["q"], c["k_cache"], c["v_cache"], *(c[n] for n in FI[:4]),
                                           c["fi_tokens"], c["cfg"].scale)}


_REFERENCE = {"input_norm": _r_input_norm, "qk_norm_rope": _r_qk_norm_rope, "attention": _r_attention,
              "add_norm": _r_add_norm, "route": _r_route, "gate_up": _r_gate_up, "silu_mul": _r_silu_mul,
              "down": _r_down, "residual": _r_residual, "p_input_norm": _r_input_norm,
              "p_qk_norm_rope": _r_qk_norm_rope, "p_attention": _r_p_attention, "p_add_norm": _r_add_norm,
              "p_moe": _r_p_moe}


def constants(model) -> dict:
    """The context entries that are the model's constants, for the lab's hold process."""
    return {"cfg": layer_config(model)}


def load_model():
    """The model as a launch loads it, for the lab's hold process."""
    from inference_server.config import load_settings
    from inference_server.server import build_backend
    return build_backend(load_settings()).model


def reference(stations: tuple[Station, ...] = DECODE) -> tuple[Station, ...]:
    """`stations` (DECODE or PREFILL) in torch, for the lab's reference run: the same names, reads and writes, no fused
    or Triton kernel (the prefill experts' choice excepted, `_picks`), in the inputs' dtype (fp32 when the lab upcasts
    them), pure (the pool copied before its write). fp8 weights are dequantized by their scales; activations are never
    quantized."""
    return functional(tuple(replace(s, fn=_REFERENCE.get(s.name, s.fn)) for s in stations))
