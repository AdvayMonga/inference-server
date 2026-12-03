import torch
from torch.utils.cpp_extension import load_inline
import inference_server.models.stations as _st
from inference_server.models import qwen3_moe as _q

_CPP = r"""
#include <torch/extension.h>
void route(torch::Tensor logits, torch::Tensor y, torch::Tensor sorted_ids, torch::Tensor expert_ids,
           torch::Tensor tok, torch::Tensor pair_w, torch::Tensor sorted32, torch::Tensor expert32,
           torch::Tensor sorted_tok, torch::Tensor sorted_w,
           int64_t n_blocks, int64_t n_blocks32, int64_t renorm);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define E_ 128
#define K_ 8
#define BM 16
#define MAXM 2048
#define MAXS 4096

__global__ void __launch_bounds__(1024) route_kernel(
    const __nv_bfloat16* __restrict__ logits, float* __restrict__ y,
    int* __restrict__ sorted_ids, int* __restrict__ expert_ids, int* __restrict__ tok,
    float* __restrict__ pair_w, int* __restrict__ sorted32, int* __restrict__ expert32,
    int* __restrict__ sorted_tok, float* __restrict__ sorted_w,
    int T, int n4, int n_blocks, int n_blocks32, int renorm, long long stride_l)
{
  if (blockIdx.x > 0) {
    float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    float4* y4 = reinterpret_cast<float4*>(y);
    int stride = (gridDim.x - 1) * blockDim.x;
    for (int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x; i < n4; i += stride) y4[i] = z;
    return;
  }
  __shared__ int s_e[MAXM];
  __shared__ float s_w[MAXM];
  __shared__ int s_sorted[MAXS];
  __shared__ int s_cnt[E_];
  __shared__ int s_pstart[E_];
  __shared__ int s_pend[E_];
  __shared__ int s_cnt2[E_];
  __shared__ int s_pstart2[E_];
  __shared__ int s_pend2[E_];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  const int M = T * K_;
  const int S = n_blocks * BM;
  if (tid < E_) s_cnt[tid] = 0;
  __syncthreads();

  for (int t = warp; t < T; t += nw) {
    const __nv_bfloat16* row = logits + (long long)t * stride_l;
    uint2 raw = *reinterpret_cast<const uint2*>(row + lane * 4);
    unsigned b[4];
    b[0] = raw.x & 0xFFFFu; b[1] = raw.x >> 16; b[2] = raw.y & 0xFFFFu; b[3] = raw.y >> 16;
    float x[4];
    unsigned key[4];
    float mx = __int_as_float(0xff800000);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[j] = __uint_as_float(b[j] << 16);
      mx = fmaxf(mx, x[j]);
      unsigned bb = (b[j] == 0x8000u) ? 0u : b[j];
      unsigned ord = (bb & 0x8000u) ? ((~bb) & 0xFFFFu) : (bb | 0x8000u);
      key[j] = (ord << 16) | (0xFFFFu - (unsigned)(lane * 4 + j));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) s += __expf(x[j] - mx);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);

    int myidx = 0;
#pragma unroll
    for (int k = 0; k < K_; ++k) {
      unsigned m = max(max(key[0], key[1]), max(key[2], key[3]));
      unsigned w = __reduce_max_sync(0xffffffffu, m);
      int idx = (int)(0xFFFFu - (w & 0xFFFFu));
      if (lane == k) myidx = idx;
#pragma unroll
      for (int j = 0; j < 4; ++j) if (lane * 4 + j == idx) key[j] = 0u;
    }
    float v = 0.f;
    if (lane < K_) {
      float xv = __bfloat162float(row[myidx]);
      v = __expf(xv - mx) / s;
    }
    float total = v;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
    if (lane < K_) {
      float wv = renorm ? (v / total) : v;
      int i = t * K_ + lane;
      s_e[i] = myidx;
      s_w[i] = wv;
      tok[i] = t;
      pair_w[i] = wv;
      atomicAdd(&s_cnt[myidx], 1);
    }
  }
  __syncthreads();

  if (warp == 0) {
    int c[4], p[4];
    int loc = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      c[j] = s_cnt[lane * 4 + j];
      p[j] = (c[j] + BM - 1) / BM * BM;
      loc += p[j];
    }
    int incl = loc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += n;
    }
    int base = incl - loc;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s_pstart[lane * 4 + j] = base;
      base += p[j];
      s_pend[lane * 4 + j] = base;
      s_cnt[lane * 4 + j] = 0;
    }
    if (n_blocks32 > 0) {
      int p2[4];
      int loc2 = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        p2[j] = (c[j] + 31) / 32 * 32;
        loc2 += p2[j];
      }
      int incl2 = loc2;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, incl2, o);
        if (lane >= o) incl2 += n;
      }
      int base2 = incl2 - loc2;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s_pstart2[lane * 4 + j] = base2;
        base2 += p2[j];
        s_pend2[lane * 4 + j] = base2;
        s_cnt2[lane * 4 + j] = 0;
      }
    }
  }
  for (int i = tid; i < S; i += blockDim.x) {
    s_sorted[i] = M;
    sorted_tok[i] = T;
    sorted_w[i] = 0.f;
  }
  if (n_blocks32 > 0) {
    for (int i = tid; i < n_blocks32 * 32; i += blockDim.x) sorted32[i] = M;
  }
  __syncthreads();

  for (int i = tid; i < M; i += blockDim.x) {
    int e = s_e[i];
    int r = atomicAdd(&s_cnt[e], 1);
    int pos = s_pstart[e] + r;
    s_sorted[pos] = i;
    sorted_tok[pos] = i >> 3;
    sorted_w[pos] = s_w[i];
    if (n_blocks32 > 0) {
      int r2 = atomicAdd(&s_cnt2[e], 1);
      sorted32[s_pstart2[e] + r2] = i;
    }
  }
  for (int bidx = tid; bidx < n_blocks; bidx += blockDim.x) {
    int rowi = bidx * BM;
    int lo = 0, hi = E_;
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (s_pend[mid] > rowi) hi = mid; else lo = mid + 1;
    }
    expert_ids[bidx] = lo;   // E_ (128) when past the last expert's rows
  }
  if (n_blocks32 > 0) {
    for (int bidx = tid; bidx < n_blocks32; bidx += blockDim.x) {
      int rowi = bidx * 32;
      int lo = 0, hi = E_;
      while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (s_pend2[mid] > rowi) hi = mid; else lo = mid + 1;
      }
      expert32[bidx] = lo;
    }
  }
  __syncthreads();
  for (int i = tid; i < S; i += blockDim.x) sorted_ids[i] = s_sorted[i];
}

void route(torch::Tensor logits, torch::Tensor y, torch::Tensor sorted_ids, torch::Tensor expert_ids,
           torch::Tensor tok, torch::Tensor pair_w, torch::Tensor sorted32, torch::Tensor expert32,
           torch::Tensor sorted_tok, torch::Tensor sorted_w,
           int64_t n_blocks, int64_t n_blocks32, int64_t renorm) {
  int T = (int)logits.size(0);
  int n4 = (int)(y.numel() / 4);
  int Z = (n4 + 4095) / 4096;
  if (Z < 1) Z = 1;
  if (Z > 264) Z = 264;
  auto stream = at::cuda::getCurrentCUDAStream();
  route_kernel<<<1 + Z, 1024, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()), y.data_ptr<float>(),
      sorted_ids.data_ptr<int>(), expert_ids.data_ptr<int>(), tok.data_ptr<int>(), pair_w.data_ptr<float>(),
      sorted32.data_ptr<int>(), expert32.data_ptr<int>(),
      sorted_tok.data_ptr<int>(), sorted_w.data_ptr<float>(),
      T, n4, (int)n_blocks, (int)n_blocks32, (int)renorm, (long long)logits.stride(0));
}
"""

_ext = load_inline(name="route_fast_warp_v2", cpp_sources=_CPP, cuda_sources=_CUDA, functions=["route"],
                   extra_cuda_cflags=["-O3"], verbose=False)

_NAMES = ['router', 'route', 'gate_up', 'silu_mul', 'down', 'residual']
_INPUTS = ['n', 'w.router', 'w.gate_up', 'w.gate_up_scale', 'w.down', 'w.down_scale', 'h']
_OUTPUTS = ['h']
_CONST = {}
_CONST['cfg'] = _st.LayerConfig(**{'num_q_heads': 32, 'num_kv_heads': 4, 'head_dim': 128, 'scale': 0.08838834764831845, 'eps': 1e-06, 'num_experts': 128, 'top_k': 8, 'norm_topk_prob': True})
_CONST['layers'] = [0, 16, 32, 47]
_PURE = _st.DECODE
_ROUTE_ORIG = [s.fn for s in _PURE if s.name == 'route'][0]


def _route_fast(c):
    cfg, logits, n = c["cfg"], c["logits"], c["n"]
    T, E = logits.shape
    N = n.shape[-1]
    M = T * cfg.top_k
    if (E != 128 or cfg.num_experts != 128 or cfg.top_k != 8 or T < 1 or T > 256
            or logits.dtype != torch.bfloat16 or logits.stride(1) != 1 or logits.stride(0) % 4 != 0
            or logits.data_ptr() % 8 != 0 or N % 4 != 0 or _q.moe_block_m(M) != 16):
        return _ROUTE_ORIG(c)
    dev = logits.device
    n_blocks = (M + E * 15) // 16
    y = torch.empty(T, N, dtype=torch.float32, device=dev)
    sorted_ids = torch.empty(n_blocks * 16, dtype=torch.int32, device=dev)
    expert_ids = torch.empty(n_blocks, dtype=torch.int32, device=dev)
    tok = torch.empty(M, dtype=torch.int32, device=dev)
    pair_w = torch.empty(M, dtype=torch.float32, device=dev)
    sorted_tok = torch.empty(n_blocks * 16, dtype=torch.int32, device=dev)
    sorted_w = torch.empty(n_blocks * 16, dtype=torch.float32, device=dev)
    res = {}
    if M >= _q.MOE_A8_MIN_PAIRS:
        nb32 = (M + E * 31) // 32
        s32 = torch.empty(nb32 * 32, dtype=torch.int32, device=dev)
        e32 = torch.empty(nb32, dtype=torch.int32, device=dev)
        res = {"sorted_ids32": s32, "expert_ids32": e32}
    else:
        nb32 = 0
        s32, e32 = sorted_ids, expert_ids
    _ext.route(logits, y, sorted_ids, expert_ids, tok, pair_w, s32, e32, sorted_tok, sorted_w, n_blocks, nb32,
               1 if cfg.norm_topk_prob else 0)
    out = {"sorted_ids": sorted_ids, "expert_ids": expert_ids, "tok": tok, "pair_w": pair_w, "y": y,
           "sorted_tok": sorted_tok, "sorted_w": sorted_w}
    out.update(res)
    return out


import triton
import triton.language as tl

_GU_BASE = [
    (64, 128, 4, 4), (64, 128, 6, 4), (128, 128, 4, 4), (128, 128, 4, 8), (64, 256, 4, 4),
    (32, 256, 4, 4), (128, 256, 3, 4), (128, 256, 3, 8), (64, 256, 5, 4), (32, 512, 3, 4),
    (64, 512, 3, 4), (32, 128, 6, 4), (32, 256, 6, 4), (32, 512, 4, 4), (16, 512, 4, 4),
    (32, 256, 8, 4),
]
_GU_CONFIGS = [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk, "SWAP": sw}, num_stages=st, num_warps=wp)
               for (bn, bk, st, wp) in _GU_BASE for sw in (False, True)]
_GU_CONFIGS = [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk, "SWAP": sw, "SWAP_AB": sab}, num_stages=st, num_warps=wp)
               for (bn, bk, st, wp) in _GU_BASE for sw in (False, True) for sab in (False, True)]

_DN_BASE = [
    (64, 256, 3, 4), (64, 128, 4, 4), (64, 256, 4, 4), (128, 128, 4, 4), (128, 256, 3, 4),
    (32, 256, 4, 4), (32, 128, 6, 4), (128, 128, 4, 8), (64, 128, 6, 4), (32, 256, 6, 4),
    (16, 256, 4, 4),
]
_DN_CONFIGS = [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk, "SWAP": sw}, num_stages=st, num_warps=wp)
               for (bn, bk, st, wp) in _DN_BASE for sw in (False, True)]
_DN_CONFIGS = [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk, "SWAP": sw, "SWAP_AB": sab}, num_stages=st, num_warps=wp)
               for (bn, bk, st, wp) in _DN_BASE for sw in (False, True) for sab in (False, True)]


@triton.jit
def _gu_kernel(A, TOK, W, SCALE, C, SORTED, EXPERT_IDS, M, N, K, T,
               stride_am, stride_wn, stride_wk, stride_cm,
               E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
               SWAP: tl.constexpr):
    if SWAP:
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(0)
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    e = tl.load(EXPERT_IDS + pid_m)
    if e >= E:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.load(SORTED + offs_m)
    valid = rows < M
    src = tl.load(TOK + rows, mask=valid, other=0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + src[:, None].to(tl.int64) * stride_am + offs_k[None, :]
    w_ptrs = W + e.to(tl.int64) * N * stride_wn + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
        w = tl.load(w_ptrs, eviction_policy="evict_first")
        acc += tl.dot(a.to(tl.float16), tl.trans(w.to(tl.float16)))
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * stride_wk
    acc = acc * tl.load(SCALE + e.to(tl.int64) * N + offs_n)[None, :]
    c_ptrs = C + rows[:, None].to(tl.int64) * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=valid[:, None])


_PDL = hasattr(getattr(tl, "extra", None), "cuda") and hasattr(tl.extra.cuda, "gdc_wait")


@triton.jit
def _gu_kernel2(A, TOK, W, SCALE, C, SORTED, EXPERT_IDS, M, N, K, T,
                stride_am, stride_wn, stride_wk, stride_cm,
                E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                SWAP: tl.constexpr, SWAP_AB: tl.constexpr, USE_GDC: tl.constexpr):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    if SWAP:
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(0)
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    e = tl.load(EXPERT_IDS + pid_m)
    if e >= E:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.load(SORTED + offs_m)
    valid = rows < M
    src = tl.load(TOK + offs_m)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    sc = tl.load(SCALE + e.to(tl.int64) * N + offs_n)
    w_ptrs = W + e.to(tl.int64) * N * stride_wn + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    if SWAP_AB:
        a_ptrs = A + src[None, :].to(tl.int64) * stride_am + offs_k[:, None]
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=valid[None, :], other=0.0)
            w = tl.load(w_ptrs, eviction_policy="evict_first")
            acc += tl.dot(w.to(tl.float16), a.to(tl.float16))
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K * stride_wk
        acc = acc * sc[:, None]
        c_ptrs = C + rows[None, :].to(tl.int64) * stride_cm + offs_n[:, None]
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=valid[None, :])
    else:
        a_ptrs = A + src[:, None].to(tl.int64) * stride_am + offs_k[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
            w = tl.load(w_ptrs, eviction_policy="evict_first")
            acc += tl.dot(a.to(tl.float16), tl.trans(w.to(tl.float16)))
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K * stride_wk
        acc = acc * sc[None, :]
        c_ptrs = C + rows[:, None].to(tl.int64) * stride_cm + offs_n[None, :]
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=valid[:, None])


# FROZEN-AUTOTUNE: the configs this program's autotune chose, as a table (no tuning at run time)
def _frozen_key(arg_names, keys, args, kwargs):
    """What an autotuner keys on, by argument name: its `key` args, then every tensor arg's dtype."""
    named = dict(zip(arg_names, args))
    named.update((k, v) for k, v in kwargs.items() if k in arg_names)
    vals = [named[k] for k in keys if k in named] + [str(v.dtype) for v in named.values() if hasattr(v, "dtype")]
    return [v if v is None or isinstance(v, (bool, int, float, str)) else str(v) for v in vals]


def _frozen_pick(table, key):
    """The launch config tuned for `key`, else for the nearest tuned key."""
    def num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    def rank(row):
        k = row[0]
        if len(k) != len(key):
            return (2, 1, 0.0)
        pairs = list(zip(k, key))
        same = all(a == b for a, b in pairs if not (num(a) and num(b)))
        above = all(a >= b for a, b in pairs if num(a) and num(b))
        far = sum(abs(a - b) / max(abs(a), abs(b), 1) for a, b in pairs if num(a) and num(b))
        return (0 if same else 1, 0 if above else 1, far)
    return min(table, key=rank)[1]


class _FrozenTune:
    """A Triton kernel launched with the config its autotuner chose for the nearest tuned key; it never tunes."""

    def __init__(self, fn, keys, table):
        self.fn, self.keys, self.table, self.arg_names, self.picked = fn, keys, table, fn.arg_names, {}

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            key = tuple(_frozen_key(self.arg_names, self.keys, args, kwargs))
            if key not in self.picked:           # each key ranked once, as Triton caches its choice per key
                self.picked[key] = _frozen_pick(self.table, list(key))
            return self.fn[grid](*args, **kwargs, **self.picked[key])
        return launch


_gu_tuned = _FrozenTune(_gu_kernel2, ['N', 'K', 'BLOCK_M', 'T'], [
    ([1536, 2048, 16, 64, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 20, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 60, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 19, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 17, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 16, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 18, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 7, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 12, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 9, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 2, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 15, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 13, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 25, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 40, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 43, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 254, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 5, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 37, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 48, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 51, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 58, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 39, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 45, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 8, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 22, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 28, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 44, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 54, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 6, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 47, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 1, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 5}),
    ([1536, 2048, 16, 35, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 14, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 32, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': True, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 53, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 31, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 34, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 46, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 36, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 33, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 26, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 32, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 27, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 23, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 4, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 57, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 3, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 10, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 11, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 21, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 62, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 50, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 29, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 59, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 49, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 30, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 55, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 42, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 24, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 6}),
    ([1536, 2048, 16, 255, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([1536, 2048, 16, 52, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 38, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 41, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 56, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 63, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([1536, 2048, 16, 61, 'torch.bfloat16', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
])


@triton.jit
def _gu_silu_kernel(A, TOK, W, SCALE, A_SCALE, OUT, SORTED, EXPERT_IDS, M, I, K, T,
                    stride_am, stride_wn, stride_om,
                    E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(EXPERT_IDS + pid_m)
    if e >= E:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.load(SORTED + offs_m)
    valid = rows < M
    src = tl.load(TOK + rows, mask=valid, other=0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < I
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + src[:, None].to(tl.int64) * stride_am + offs_k[None, :]
    wbase = W + e.to(tl.int64) * (2 * I) * stride_wn
    accg = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    accu = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    wg_ptrs = wbase + offs_k[:, None] + offs_n[None, :] * stride_wn
    wu_ptrs = wg_ptrs + I * stride_wn
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
        wg = tl.load(wg_ptrs, mask=n_ok[None, :], other=0.0, eviction_policy="evict_first")
        wu = tl.load(wu_ptrs, mask=n_ok[None, :], other=0.0, eviction_policy="evict_first")
        accg = tl.dot(a, wg, accg, max_num_imprecise_acc=0)
        accu = tl.dot(a, wu, accu, max_num_imprecise_acc=0)
        a_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K
        wu_ptrs += BLOCK_K
    sa = tl.load(A_SCALE + src, mask=valid, other=0.0)[:, None]
    accg = accg * sa
    accu = accu * sa
    sbase = SCALE + e.to(tl.int64) * (2 * I)
    sg = tl.load(sbase + offs_n, mask=n_ok, other=0.0)
    su = tl.load(sbase + I + offs_n, mask=n_ok, other=0.0)
    g = (accg * sg[None, :]).to(tl.bfloat16).to(tl.float32)
    u = (accu * su[None, :]).to(tl.bfloat16).to(tl.float32)
    y = g * tl.sigmoid(g) * u
    o_ptrs = OUT + rows[:, None].to(tl.int64) * stride_om + offs_n[None, :]
    tl.store(o_ptrs, y.to(tl.bfloat16), mask=valid[:, None] & n_ok[None, :])


_GU2_CONFIGS = [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_stages=st, num_warps=wp)
                for (bn, bk, st, wp) in [(64, 256, 3, 4), (64, 256, 4, 4), (32, 256, 4, 4), (32, 512, 3, 4),
                                         (64, 128, 4, 4), (128, 128, 3, 4), (128, 256, 3, 8), (64, 512, 2, 4),
                                         (32, 128, 5, 4)]]
_gu2_tuned = _FrozenTune(_gu_silu_kernel, ['I', 'K', 'T'], [
    ([768, 2048, 256, 'torch.float8_e4m3fn', 'torch.int32', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
])

from inference_server.models import moe_kernel as _mk
_SILU_ORIG = [s.fn for s in _PURE if s.name == 'silu_mul'][0]


@triton.jit
def _silu_pdl_kernel(X, Y, stride_x, stride_y, I: tl.constexpr, BLOCK: tl.constexpr, USE_GDC: tl.constexpr):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < I
    g = tl.load(X + row * stride_x + cols, mask=m, other=0.0).to(tl.float32)
    u = tl.load(X + row * stride_x + I + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + row * stride_y + cols, (g * tl.sigmoid(g) * u).to(tl.bfloat16), mask=m)


def _silu_maybe(c):
    if c.get("_fused"):
        return {}
    x = c.get("hgu")
    if _PDL and x is not None and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous():
        M, two_i = x.shape
        I = two_i // 2
        y = torch.empty(M, I, dtype=torch.bfloat16, device=x.device)
        BLOCK = 1024
        _silu_pdl_kernel[(M, triton.cdiv(I, BLOCK))](x, y, x.stride(0), y.stride(0), I=I, BLOCK=BLOCK,
                                                     USE_GDC=True, launch_pdl=True)
        return {"act": y}
    return _SILU_ORIG(c)


@triton.jit
def _dn_kernel(A, W, SCALE, OUT, SORTED, EXPERT_IDS, TOK, PAIR_W, M, N, K, T,
               stride_am, stride_wn, stride_wk, stride_om,
               E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
               SWAP: tl.constexpr):
    if SWAP:
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(0)
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    e = tl.load(EXPERT_IDS + pid_m)
    if e >= E:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.load(SORTED + offs_m)
    valid = rows < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + rows[:, None].to(tl.int64) * stride_am + offs_k[None, :]
    w_ptrs = W + e.to(tl.int64) * N * stride_wn + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
        w = tl.load(w_ptrs, eviction_policy="evict_first")
        acc += tl.dot(a.to(tl.float16), tl.trans(w.to(tl.float16)))
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * stride_wk
    acc = acc * tl.load(SCALE + e.to(tl.int64) * N + offs_n)[None, :]
    acc = acc * tl.load(PAIR_W + rows, mask=valid, other=0.0)[:, None]
    t = tl.load(TOK + rows, mask=valid, other=0).to(tl.int64)
    offs_nv = tl.max_contiguous(tl.multiple_of(offs_n, 8), 8)
    tl.atomic_add(OUT + t[:, None] * stride_om + offs_nv[None, :], acc, mask=valid[:, None], sem="relaxed")


@triton.jit
def _dn_kernel2(A, W, SCALE, OUT, SORTED, EXPERT_IDS, TOK, PAIR_W, M, N, K, T,
                stride_am, stride_wn, stride_wk, stride_om,
                E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                SWAP: tl.constexpr, SWAP_AB: tl.constexpr, USE_GDC: tl.constexpr):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    if SWAP:
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(0)
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    e = tl.load(EXPERT_IDS + pid_m)
    if e >= E:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.load(SORTED + offs_m)
    valid = rows < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    w_ptrs = W + e.to(tl.int64) * N * stride_wn + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    pw = tl.load(PAIR_W + offs_m)
    t = tl.load(TOK + offs_m).to(tl.int64)
    sc = tl.load(SCALE + e.to(tl.int64) * N + offs_n)
    if SWAP_AB:
        a_ptrs = A + rows[None, :].to(tl.int64) * stride_am + offs_k[:, None]
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=valid[None, :], other=0.0)
            w = tl.load(w_ptrs, eviction_policy="evict_first")
            acc += tl.dot(w.to(tl.float16), a.to(tl.float16))
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K * stride_wk
        acc = acc * sc[:, None]
        acc = acc * pw[None, :]
        tl.atomic_add(OUT + t[None, :] * stride_om + offs_n[:, None], acc, mask=valid[None, :], sem="relaxed")
    else:
        a_ptrs = A + rows[:, None].to(tl.int64) * stride_am + offs_k[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
            w = tl.load(w_ptrs, eviction_policy="evict_first")
            acc += tl.dot(a.to(tl.float16), tl.trans(w.to(tl.float16)))
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K * stride_wk
        acc = acc * sc[None, :]
        acc = acc * pw[:, None]
        offs_nv = tl.max_contiguous(tl.multiple_of(offs_n, 8), 8)
        tl.atomic_add(OUT + t[:, None] * stride_om + offs_nv[None, :], acc, mask=valid[:, None], sem="relaxed")


_dn_tuned = _FrozenTune(_dn_kernel2, ['N', 'K', 'BLOCK_M', 'T'], [
    ([2048, 768, 16, 64, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 20, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 60, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 19, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 17, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 16, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 18, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 7, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 12, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 9, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 2, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 15, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 13, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 25, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 40, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 43, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 254, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 5, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 37, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 48, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 51, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 58, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 39, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 45, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 8, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 22, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 28, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 44, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 54, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 6, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 47, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 8, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 1, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': True, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 35, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 14, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 53, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 31, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 34, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 46, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 36, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 33, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 26, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 32, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 27, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 23, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 4, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 57, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 3, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 8, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 10, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 11, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 21, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 62, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 50, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 29, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 59, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 49, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 8, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 30, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 55, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 42, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 24, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 255, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 52, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 38, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 256, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 3}),
    ([2048, 768, 16, 41, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 56, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 63, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 64, 'BLOCK_K': 128, 'SWAP': True, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
    ([2048, 768, 16, 61, 'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.float32', 'torch.int32', 'torch.int32', 'torch.int32', 'torch.float32'], {'BLOCK_N': 128, 'BLOCK_K': 128, 'SWAP': False, 'SWAP_AB': False, 'num_warps': 4, 'num_ctas': 1, 'num_stages': 4}),
])

_GU_ORIG = [s.fn for s in _PURE if s.name == 'gate_up'][0]
_DN_ORIG = [s.fn for s in _PURE if s.name == 'down'][0]


def _gate_up_fast(c):
    n = c["n"]
    flat = n.reshape(-1, n.shape[-1])
    tok = c["tok"]
    M = tok.numel()
    w, ws = c["w.gate_up"], c["w.gate_up_scale"]
    if (M >= _q.MOE_A8_MIN_PAIRS and ws is not None and w.dtype == torch.float8_e4m3fn
            and w.shape[2] % 512 == 0 and w.is_contiguous() and _q.moe_block_m(M) == 16
            and flat.dtype == torch.bfloat16 and flat.shape[1] <= 8192 and ws.is_contiguous()):
        E, N2, K = w.shape
        I = N2 // 2
        flatc = flat.contiguous()
        a, sa = _mk.quant_rows(flatc)
        act = torch.empty(M, I, dtype=torch.bfloat16, device=flat.device)
        expert_ids = c["expert_ids"]
        nb = expert_ids.numel()
        grid2 = lambda meta: (nb, triton.cdiv(I, meta["BLOCK_N"]))
        _gu2_tuned[grid2](a, tok, w, ws, sa, act, c["sorted_ids"], expert_ids, M, I, K, flatc.shape[0],
                          a.stride(0), w.stride(1), act.stride(0), E=E, BLOCK_M=16)
        return {"act": act, "_fused": True}
    if (ws is None or "sorted_tok" not in c or w.dtype != torch.float8_e4m3fn or M >= _q.MOE_A8_MIN_PAIRS
            or _q.moe_block_m(M) != 16
            or flat.dtype != torch.bfloat16 or flat.stride(1) != 1 or w.stride(2) != 1
            or w.shape[1] % 256 != 0 or w.shape[2] % 512 != 0 or not ws.is_contiguous()):
        return _GU_ORIG(c)
    E, N, K = w.shape
    sorted_ids, expert_ids = c["sorted_ids"], c["expert_ids"]
    C = torch.empty(M, N, dtype=torch.bfloat16, device=flat.device)
    nb = expert_ids.numel()
    grid = lambda meta: ((triton.cdiv(N, meta["BLOCK_N"]), nb) if meta["SWAP"]
                         else (nb, triton.cdiv(N, meta["BLOCK_N"])))
    _gu_tuned[grid](flat, c["sorted_tok"], w, ws, C, sorted_ids, expert_ids, M, N, K, flat.shape[0],
                    flat.stride(0), w.stride(1), w.stride(2), C.stride(0), E=E, BLOCK_M=16,
                    USE_GDC=_PDL, launch_pdl=_PDL)
    return {"hgu": C}


def _down_fast(c):
    act, tok, out = c["act"], c["tok"], c["y"]
    M = tok.numel()
    w, ws = c["w.down"], c["w.down_scale"]
    if (M >= _q.MOE_A8_MIN_PAIRS and "sorted_ids32" in c and ws is not None and w.dtype == torch.float8_e4m3fn
            and act.dtype == torch.bfloat16 and act.stride(1) == 1 and w.stride(2) == 1 and ws.is_contiguous()
            and out.dtype == torch.float32 and act.shape[1] <= 8192):
        qa, sact = _mk.quant_rows(act)
        _mk.moe_gemm_scatter(qa, w, c["sorted_ids32"], c["expert_ids32"], M, tok, c["pair_w"], out,
                             block_m=32, w_scale=ws, a_scale=sact)
        return {"y": out}
    if (ws is None or w.dtype != torch.float8_e4m3fn or M >= _q.MOE_A8_MIN_PAIRS or _q.moe_block_m(M) != 16
            or "sorted_tok" not in c or act.dtype != torch.bfloat16 or act.stride(1) != 1 or w.stride(2) != 1
            or w.shape[1] % 256 != 0 or w.shape[2] % 256 != 0 or not ws.is_contiguous()
            or out.dtype != torch.float32 or out.stride(1) != 1):
        return _DN_ORIG(c)
    E, N, K = w.shape
    sorted_ids, expert_ids = c["sorted_ids"], c["expert_ids"]
    nb = expert_ids.numel()
    grid = lambda meta: ((triton.cdiv(N, meta["BLOCK_N"]), nb) if meta["SWAP"]
                         else (nb, triton.cdiv(N, meta["BLOCK_N"])))
    _dn_tuned[grid](act, w, ws, out, sorted_ids, expert_ids, c["sorted_tok"], c["sorted_w"], M, N, K, out.shape[0],
                    act.stride(0), w.stride(1), w.stride(2), out.stride(0), E=E, BLOCK_M=16,
                    USE_GDC=_PDL, launch_pdl=_PDL)
    return {"y": out}


_REPL = {'route': _route_fast, 'gate_up': _gate_up_fast, 'down': _down_fast, 'silu_mul': _silu_maybe}
_STATIONS = [_REPL.get(s.name, s.fn) for s in _PURE if s.name in _NAMES]


def kernel(*xs):
    ctx = {**_CONST, **dict(zip(_INPUTS, xs))}
    for fn in _STATIONS:
        ctx.update(fn(ctx))
    return tuple(ctx[o] for o in _OUTPUTS)


def _own(c):
    import inference_server.models.stations as _eng
    names = [s.name for s in _eng.DECODE]
    ctx = dict(c)
    for s in _eng.DECODE[names.index('router'):names.index('residual') + 1]:
        ctx.update(s.fn(ctx))
    return {k: ctx[k] for k in _OUTPUTS}


def _override(c):
    consts = globals().get('_CONST', {})
    if any(v is None and c.get(k) is not None for k, v in consts.items()
           if k in c and not k.startswith('w.')):
        return _own(c)
    bad = [k for k, v in consts.items() if k in c and not (c[k] is None if v is None else
                                                           type(c[k]) is type(v) and c[k] == v)]
    if bad:
        raise ValueError(f'region override {list(OVERRIDES)}: the engine passes {bad} unlike the values '
                         f'it was built with ({ {k: _CONST[k] for k in bad} }): rebuild it for this engine')
    out = kernel(*(c[k] for k in _INPUTS))
    return dict(zip(_OUTPUTS, out if isinstance(out, (tuple, list)) else (out,)))


OVERRIDES = {('router', 'residual'): _override}
