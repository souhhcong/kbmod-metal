"""Compare ways to run the steps other than the search on an Apple silicon GPU.

Metal has no double type. For the psi/phi curve extraction (gatherPsiPhiCurves in CUDA) and each step
that uses PyTorch, this measures the speed and accuracy of single precision (f32) and of:

  df64    double-float: a value is the unevaluated sum of two floats (~48 bits)
  soft64  IEEE 754 double precision written with 64-bit integers (exactly 53 bits)
  ozaki   the Ozaki scheme: split the inputs into slices of few bits, such that products of slices
          can be summed in f32 without rounding, and add up those partial results in df64

Usage: python benchmarks/bench_metal_precision.py [gather] [psf] [median] [sigmag] [brightness] [cnn]
"""

import math
import sys
import time

import numpy as np
import torch

import kbmod.search as kb

SHADERS = """
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// --- double-float arithmetic. x is the leading part. -----------------------------------
inline float2 quick_two_sum(float a, float b) { float s = a + b; return float2(s, b - (s - a)); }
inline float2 two_sum(float a, float b) {
    float s = a + b; float bb = s - a;
    return float2(s, (a - (s - bb)) + (b - bb));
}
inline float2 two_prod(float a, float b) { float p = a * b; return float2(p, fma(a, b, -p)); }
inline float2 df_add(float2 a, float b) { float2 s = two_sum(a.x, b); return quick_two_sum(s.x, s.y + a.y); }
inline float2 df_add(float2 a, float2 b) {
    float2 s = two_sum(a.x, b.x); float2 t = two_sum(a.y, b.y);
    s = quick_two_sum(s.x, s.y + t.x);
    return quick_two_sum(s.x, s.y + t.y);
}
inline float2 df_mul(float2 a, float2 b) {
    float2 p = two_prod(a.x, b.x);
    return quick_two_sum(p.x, p.y + (a.x * b.y + a.y * b.x));
}
inline float2 df_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    float2 r = df_add(a, df_mul(float2(-q1, 0), b));
    float q2 = r.x / b.x;
    r = df_add(r, df_mul(float2(-q2, 0), b));
    return df_add(quick_two_sum(q1, q2), r.x / b.x);
}

// --- IEEE double arithmetic on the bits, for normal numbers and zero (after SoftFloat). ------
inline ulong round_pack(ulong sign, long exp, ulong sig) {
    ulong bits = sig & 0x3FF;
    sig = (sig + 0x200) >> 10;
    if (bits == 0x200) sig &= ~1ul;
    return (sig == 0) ? sign : sign + (ulong(exp) << 52) + sig;
}
inline ulong shift_jam(ulong v, long n) {
    if (n == 0) return v;
    return (n < 64) ? ((v >> n) | ulong((v << (64 - n)) != 0)) : ulong(v != 0);
}
constant ulong SIGN = 1ul << 63;
constant ulong FRAC = (1ul << 52) - 1;
inline ulong f64_mul(ulong a, ulong b) {
    ulong sign = (a ^ b) & SIGN;
    if ((a << 1) == 0 || (b << 1) == 0) return sign;
    long exp = long((a >> 52) & 0x7FF) + long((b >> 52) & 0x7FF) - 0x3FF;
    ulong x = ((a & FRAC) | (1ul << 52)) << 10, y = ((b & FRAC) | (1ul << 52)) << 11;
    ulong z = mulhi(x, y) | ulong((x * y) != 0);
    if (long(z << 1) >= 0) { z <<= 1; --exp; }
    return round_pack(sign, exp, z);
}
inline ulong f64_add(ulong a, ulong b) {
    if ((a << 1) == 0) return b;
    if ((b << 1) == 0) return a;
    if ((a & ~SIGN) < (b & ~SIGN)) { ulong t = a; a = b; b = t; }
    ulong sign = a & SIGN;
    long exp = long((a >> 52) & 0x7FF), diff = exp - long((b >> 52) & 0x7FF);
    ulong x = ((a & FRAC) | (1ul << 52)) << 10;
    ulong y = shift_jam(((b & FRAC) | (1ul << 52)) << 10, diff);
    ulong z = ((a ^ b) & SIGN) ? x - y : x + y;
    if (z == 0) return 0;
    if (z >> 63) { z = shift_jam(z, 1); ++exp; }
    long lead = long(clz(z)) - 1;
    return round_pack(sign, exp - lead - 1, z << lead);
}
inline ulong f64_from(float v) {
    uint u = as_type<uint>(v);
    if ((u << 1) == 0) return ulong(u) << 32;
    return (ulong(u & 0x80000000u) << 32) | ((ulong((u >> 23) & 0xFF) + 896) << 52) | (ulong(u & 0x7FFFFFu) << 29);
}
inline float f64_to_float(ulong a) {  // Round to nearest even.
    long exp = long((a >> 52) & 0x7FF) - 896;
    if (exp <= 0) return 0.0f;
    ulong sig = a & FRAC;
    uint u = uint(sig >> 29) + (uint(exp) << 23);
    ulong rest = sig & 0x1FFFFFFF;
    if (rest > 0x10000000 || (rest == 0x10000000 && (u & 1))) ++u;
    return as_type<float>(u | uint((a & SIGN) >> 32));
}

// --- Pixel prediction: floor(float(pos + vel * time + 0.5)) ------------------------------
// The time is passed as double bits and as two floats that add up to it.
inline int index_f32(float pos, float vel, float2 t, ulong) { return int(floor(pos + vel * t.x + 0.5f)); }
inline int index_df64(float pos, float vel, float2 t, ulong) {
    float2 p = two_prod(vel, t.x);
    p = quick_two_sum(p.x, p.y + vel * t.y);
    return int(floor(df_add(df_add(p, pos), 0.5f).x));
}
inline float2 split12(float a) { float c = 4097.0f * a; float hi = c - (c - a); return float2(hi, a - hi); }
inline int index_ozaki(float pos, float vel, float2 t, ulong) {
    // One product instead of a sum, so slices of 12 bits have exact products.
    float2 v = split12(vel), t1 = split12(t.x), t2 = split12(t.y);
    float2 s = two_sum(v.x * t1.x, v.x * t1.y);
    s = df_add(s, v.y * t1.x); s = df_add(s, v.y * t1.y);
    s = df_add(s, v.x * t2.x); s = df_add(s, v.x * t2.y);
    s = df_add(s, v.y * t2.x); s = df_add(s, v.y * t2.y);
    return int(floor(df_add(df_add(s, pos), 0.5f).x));
}
inline int index_soft64(float pos, float vel, float2, ulong t) {
    ulong p = f64_add(f64_from(pos), f64_mul(t, f64_from(vel)));
    return int(floor(f64_to_float(f64_add(p, f64_from(0.5f)))));
}

#define GATHER(NAME)                                                                             \\
kernel void index_##NAME(device const float4* trj [[buffer(0)]], device const float2* t [[buffer(1)]], \\
                         device const ulong* t64 [[buffer(2)]], device int2* out [[buffer(3)]],  \\
                         constant long& T [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {  \\
    float4 j = trj[g.y];                                                                         \\
    out[long(g.y) * T + g.x] = int2(index_##NAME(j.x, j.z, t[g.x], t64[g.x]),                    \\
                                    index_##NAME(j.y, j.w, t[g.x], t64[g.x]));                   \\
}                                                                                                \\
kernel void gather_##NAME(device const float4* trj [[buffer(0)]], device const float2* t [[buffer(1)]], \\
                          device const ulong* t64 [[buffer(2)]], device float* out [[buffer(3)]], \\
                          constant long& T [[buffer(4)]], device const float2* pp [[buffer(5)]], \\
                          constant long& W [[buffer(6)]], constant long& H [[buffer(7)]],        \\
                          uint2 g [[thread_position_in_grid]]) {                                 \\
    float4 j = trj[g.y];                                                                         \\
    int x = index_##NAME(j.x, j.z, t[g.x], t64[g.x]), y = index_##NAME(j.y, j.w, t[g.x], t64[g.x]); \\
    float2 v = 0;                                                                                \\
    if (x >= 0 && y >= 0 && x < W && y < H) v = pp[(long(g.x) * H + y) * W + x];                 \\
    out[long(g.y) * 2 * T + g.x] = isfinite(v.x) ? v.x : 0;                                      \\
    out[(long(g.y) * 2 + 1) * T + g.x] = isfinite(v.y) ? v.y : 0;                                \\
}
GATHER(f32)
GATHER(df64)
GATHER(ozaki)
GATHER(soft64)

// --- PSF convolution of an image with NaNs as in convolve_psf_and_image --------------------
kernel void conv_df64(device const float* img [[buffer(0)]], device const float* psf [[buffer(1)]],
                      device float* out [[buffer(2)]], constant long& W [[buffer(3)]],
                      constant long& H [[buffer(4)]], constant long& R [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]]) {
    long D = 2 * R + 1, x = g.x, y = g.y;
    if (!isfinite(img[y * W + x])) { out[y * W + x] = NAN; return; }
    float2 sum = 0, part = 0, total = 0;
    for (long j = -R; j <= R; ++j) for (long i = -R; i <= R; ++i) {
        float k = psf[(j + R) * D + i + R];
        total = df_add(total, k);
        if (x + i < 0 || x + i >= W || y + j < 0 || y + j >= H) continue;
        float v = img[(y + j) * W + x + i];
        if (!isfinite(v)) continue;
        sum = df_add(sum, two_prod(v, k));
        part = df_add(part, k);
    }
    out[y * W + x] = df_div(df_mul(sum, total), part).x;
}
// The last step of the Ozaki version: num * total / den.
kernel void df_scale(device const float* n0 [[buffer(0)]], device const float* n1 [[buffer(1)]],
                     device const float* d0 [[buffer(2)]], device const float* d1 [[buffer(3)]],
                     device float* out [[buffer(4)]], constant float& t0 [[buffer(5)]],
                     constant float& t1 [[buffer(6)]], uint g [[thread_position_in_grid]]) {
    out[g] = df_div(df_mul(float2(n0[g], n1[g]), float2(t0, t1)), float2(d0[g], d1[g])).x;
}

// --- Sigma-G clipping of rows that are already sorted (NaNs last) ---------------------------
kernel void sigmag_df64(device const float* sorted [[buffer(0)]], device const float* lh [[buffer(1)]],
                        device const int* count [[buffer(2)]], device const float2* q [[buffer(3)]],
                        device uchar* valid [[buffer(4)]], constant long& T [[buffer(5)]],
                        constant float& c0 [[buffer(6)]], constant float& c1 [[buffer(7)]],
                        uint g [[thread_position_in_grid]]) {
    device const float* s = sorted + long(g) * T;
    int n = count[g];
    float2 p[3];
    for (int k = 0; k < 3; ++k) {
        float2 rank = df_mul(q[k], float2(n - 1, 0));
        float lo = floor(rank.x);
        if (lo == rank.x && rank.y < 0) lo -= 1;
        float2 w = df_add(rank, -lo);
        float a = s[max(int(lo), 0)], b = s[min(int(lo) + 1, max(n - 1, 0))];
        p[k] = df_add(df_mul(two_sum(b, -a), w), a);
    }
    float2 delta = df_add(p[2], -p[0]);
    if (delta.x < 1e-5f) delta = float2(1e-5f, 0);
    float2 width = df_mul(float2(c0, c1), delta);
    float2 lower = df_add(p[1], -width), upper = df_add(p[1], width);
    for (long i = 0; i < T; ++i) {
        float v = lh[long(g) * T + i];
        valid[long(g) * T + i] = n > 0 && isfinite(v) && df_add(upper, -v).x > 0 && df_add(lower, -v).x < 0;
    }
}

// --- Median of each pixel of N stacks of T stamps with P pixels, ignoring NaNs ----------------
inline bool is_nan(float v) { return isnan(v); }
inline bool is_nan(long v) { return (v & 0x7FFFFFFFFFFFFFFFl) > 0x7FF0000000000000l; }
inline float to_key(float v) { return v; }
inline long to_key(long v) { return (v < 0) ? long(SIGN) - v : v; }  // Its own inverse.
template <typename K>
void median(device const K* data, device K* out, long T, long P, uint2 g) {
    K s[448];
    int n = 0;
    for (long t = 0; t < T; ++t) {
        K v = data[(long(g.y) * T + t) * P + g.x];
        if (is_nan(v)) continue;
        v = to_key(v);
        int k = n++;
        for (; k > 0 && s[k - 1] > v; --k) s[k] = s[k - 1];
        s[k] = v;
    }
    out[long(g.y) * P + g.x] = (n == 0) ? K(0) : to_key(s[(n - 1) / 2]);
}
kernel void median_f32(device const float* data [[buffer(0)]], device float* out [[buffer(1)]],
                       constant long& T [[buffer(2)]], constant long& P [[buffer(3)]],
                       uint2 g [[thread_position_in_grid]]) { median(data, out, T, P, g); }
kernel void median_f64(device const long* data [[buffer(0)]], device long* out [[buffer(1)]],
                       constant long& T [[buffer(2)]], constant long& P [[buffer(3)]],
                       uint2 g [[thread_position_in_grid]]) { median(data, out, T, P, g); }

// --- Brightness score: sum((sci - candidate)^2 / var) ----------------------------------------
kernel void bright_df64(device const float* sci [[buffer(0)]], device const float* var [[buffer(1)]],
                        device const float* cand [[buffer(2)]], device float2* out [[buffer(3)]],
                        constant long& T [[buffer(4)]], constant long& C [[buffer(5)]],
                        uint2 g [[thread_position_in_grid]]) {
    float c = cand[long(g.y) * C + g.x];
    float2 sum = 0;
    for (long i = 0; i < T; ++i) {
        float2 d = two_sum(sci[long(g.y) * T + i], -c);
        sum = df_add(sum, df_div(df_mul(d, d), float2(var[long(g.y) * T + i], 0)));
    }
    out[long(g.y) * C + g.x] = sum;
}
"""


# -----------------------------------------------------------------------------
# --- Helpers -----------------------------------------------------------------
# -----------------------------------------------------------------------------


def split_df(values):
    """Split float64 values into two float32 arrays that add up to them (to ~49 bits)."""
    values = np.asarray(values, dtype=np.float64)
    hi = values.astype(np.float32)
    return hi, (values - hi).astype(np.float32)


def mps(array):
    return torch.from_numpy(np.ascontiguousarray(array)).to("mps")


def timed(func, repeats=5):
    """Return the result of a function and its median run time in ms, after one warm up call."""
    func()
    times = []
    for _ in range(repeats):
        torch.mps.synchronize()
        start = time.perf_counter()
        result = func()
        torch.mps.synchronize()
        times.append(time.perf_counter() - start)
    return result, 1e3 * float(np.median(times))


def report(name, ms, text):
    print(f"  {name:<26s}{ms:9.1f} ms   {text}", flush=True)


def accuracy(result, ref64):
    """Describe the error against a float64 reference, in units of the last place of a float32."""
    good = np.isfinite(ref64)
    assert np.array_equal(good, np.isfinite(result)), "NaNs differ"
    ref32 = ref64[good].astype(np.float32)
    res32 = result[good].astype(np.float32)
    err = np.abs(res32.astype(np.float64) - ref64[good])
    ulps = np.median(err / np.spacing(np.abs(ref32)))
    exact = 100 * np.mean(res32 == ref32)
    return f"correctly rounded {exact:8.4f}%   median error {ulps:.2f} ulp, largest {err.max():.1e}"


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def df_add(hi, lo, value):
    s, e = two_sum(hi, value)
    e = e + lo
    out = s + e
    return out, e - (out - s)


def ozaki_slices(x, bits, count):
    """Split x into integer valued slices with |slice| <= 2^(bits-1), such that
    x = sum(slice[i] * scale * 2^(-bits * i)) + a remainder."""
    peak = float(x.abs().max())
    scale = 2.0 ** (math.frexp(peak)[1] - bits + 1) if peak > 0 else 1.0
    slices, rest = [], x * (1.0 / scale)
    for _ in range(count):
        part = torch.round(rest)
        slices.append(part)
        rest = (rest - part) * float(2**bits)  # Both operations are exact.
    return slices, scale


def ozaki_conv2d(x, weight, levels, **kwargs):
    """A 2D convolution as a double-float (hi, lo) using only f32 conv2d calls."""
    terms = weight.shape[1] * weight.shape[2] * weight.shape[3]
    # Each partial sum has to fit in 24 bits: terms * 2^(bits-1) * 2^(bits-1) <= 2^24.
    bits = int((24 - math.log2(terms)) // 2) + 1
    x_parts, x_scale = ozaki_slices(x, bits, levels)
    w_parts, w_scale = ozaki_slices(weight, bits, levels)
    n_out = weight.shape[0]
    hi = lo = None
    for i, x_part in enumerate(x_parts):
        # Skip the products that are below the target precision.
        kernels = torch.cat(w_parts[: levels - i])
        out = torch.nn.functional.conv2d(x_part, kernels, **kwargs)
        for j in range(levels - i):
            value = out[:, j * n_out : (j + 1) * n_out] * float(2.0 ** (-bits * (i + j)))
            hi, lo = (value, torch.zeros_like(value)) if hi is None else df_add(hi, lo, value)
    scale = x_scale * w_scale
    return hi * scale, lo * scale


# -----------------------------------------------------------------------------
# --- The steps ---------------------------------------------------------------
# -----------------------------------------------------------------------------


def bench_gather(lib):
    rng = np.random.default_rng(1)
    T, H, W, N = 100, 128, 4096, 100_000
    print(f"gather: psi/phi curves of {N} trajectories x {T} times")

    irregular = np.sort(rng.uniform(0, 30, T))
    irregular -= irregular[0]
    x, y = rng.integers(0, W, N), rng.integers(0, H, N)
    smooth = (rng.uniform(-60, 60, N).astype(np.float32), rng.uniform(-3, 3, N).astype(np.float32))
    # Velocities and times for which many of the positions are at the edge of a pixel.
    grid = (
        rng.integers(-120, 121, N).astype(np.float32) / 4,
        rng.integers(-12, 13, N).astype(np.float32) / 4,
    )
    methods = ("f32", "df64", "ozaki", "soft64")

    def inputs(times, vel):
        trj = mps(np.stack([x, y, *vel], axis=1).astype(np.float32))
        return trj, mps(np.stack(split_df(times), axis=1)), mps(times.view(np.int64).copy())

    for name, times, vel in (
        ("irregular times", irregular, smooth),
        ("times in days / 6", np.arange(T) / 6.0, grid),
        ("times in days / 10", np.arange(T) / 10.0, grid),
    ):
        # The same arithmetic as Trajectory::get_x_index().
        expected = np.stack(
            [
                np.floor((p[:, None] + times * v[:, None].astype(np.float64) + 0.5).astype(np.float32))
                for p, v in ((x, vel[0]), (y, vel[1]))
            ],
            axis=2,
        ).astype(np.int32)
        args = inputs(times, vel)
        counts = []
        for method in methods:
            out = torch.empty((N, T, 2), dtype=torch.int32, device="mps")
            getattr(lib, f"index_{method}")(*args, out, T, threads=(T, N))
            wrong = np.any(out.cpu().numpy() != expected, axis=2)
            counts.append(f"{method} {wrong.sum()}")
        print(f"  wrong pixels of {N * T:.0e}, {name + ':':<20s}" + ", ".join(counts))

    search = kb.StackSearch(T, H, W)  # Reads the curves with the kernel in KBMOD.
    psi_phi = np.empty((T, H, W, 2), dtype=np.float32)
    ones = np.ones((H, W), dtype=np.float32)
    psf = np.ones((1, 1), dtype=np.float32)
    for i in range(T):
        sci = rng.normal(0, 5, (H, W)).astype(np.float32)
        search.append_layer(sci, ones, psf)
        psi_phi[i, :, :, 0], psi_phi[i, :, :, 1] = sci, 1.0
    search.finalize_layers(list(irregular))
    trjs = [kb.Trajectory(int(a), int(b), float(c), float(d)) for a, b, c, d in zip(x, y, *smooth)]
    psfs = [psf] * T
    on_cpu = kb.StackSearch(list(psi_phi[..., 0]), list(psi_phi[..., 1]), psfs, list(irregular), -1, False)
    host, ms = timed(lambda: on_cpu.get_all_psi_phi_curves(trjs))
    report("CPU f64, 1 thread", ms, "reference")
    out, ms = timed(lambda: search.get_all_psi_phi_curves(trjs))
    report("KBMOD's Metal kernel", ms, f"{np.count_nonzero(out != host)} of {out.size} values differ")
    args, pp = inputs(irregular, smooth), mps(psi_phi)
    for method in methods:

        def run():
            out = torch.empty((N, 2 * T), device="mps")
            getattr(lib, f"gather_{method}")(*args, out, T, pp, W, H, threads=(T, N))
            return out

        _, gpu_ms = timed(run)
        out, ms = timed(lambda: run().cpu().numpy())
        differ = np.count_nonzero(out != host)
        report(
            f"Metal {method}",
            ms,
            f"{differ} of {out.size} values differ   ({gpu_ms:.1f} ms without the copy)",
        )


def psf_conv(image, kernel, device, dtype):
    """convolve_psf_and_image() with a choice of precision."""
    img = torch.tensor(image, dtype=dtype, device=device)[None, None]
    ker = torch.tensor(kernel, dtype=dtype, device=device)[None, None]
    mask = torch.isfinite(img)
    img[~mask] = 0.0
    conv = torch.nn.functional.conv2d(img, ker, padding="same")
    scale = torch.nn.functional.conv2d(mask.to(dtype), ker, padding="same").clamp(min=1e-24)
    conv = conv * (ker.sum() / scale)
    conv[~mask] = float("nan")
    return conv.squeeze().cpu().numpy()


def bench_psf(lib):
    rng = np.random.default_rng(2)
    N, R = 1024, 5
    grid = np.arange(-R, R + 1) ** 2
    psf = np.exp(-0.5 * np.add.outer(grid, grid) / 1.7**2)
    psf = (psf / psf.sum()).astype(np.float32)
    faint = rng.normal(0, 10, (N, N)).astype(np.float32)
    faint[rng.random((N, N)) < 0.02] = np.nan
    bright = faint.copy()
    spots = rng.integers(0, N, (2, 500))
    bright[spots[0], spots[1]] = 10 ** rng.uniform(3, 5, 500)

    total = split_df(psf.astype(np.float64).sum())

    def run_ozaki(image, levels):
        img = mps(image)[None, None]
        ker = mps(psf)[None, None]
        mask = torch.isfinite(img)
        img = torch.where(mask, img, 0.0)
        num = ozaki_conv2d(img, ker, levels, padding="same")
        den = ozaki_conv2d(mask.float(), ker, levels, padding="same")
        out = torch.empty(N * N, device="mps")
        flat = [part.contiguous().view(-1) for part in (*num, *den)]
        lib.df_scale(*flat, out, float(total[0]), float(total[1]), threads=N * N)
        out = torch.where(mask.view(-1), out, float("nan"))
        return out.view(N, N).cpu().numpy()

    def run_df64(image):
        img, ker = mps(image), mps(psf)
        out = torch.empty_like(img)
        lib.conv_df64(img, ker, out, N, N, R, threads=(N, N))
        return out.cpu().numpy()

    for name, image in (("noise", faint), ("noise and stars up to 1e5", bright)):
        print(f"psf: {N}x{N} image, {2 * R + 1}x{2 * R + 1} PSF, {name}")
        ref = psf_conv(image, psf, "cpu", torch.float64)
        now = psf_conv(image, psf, "cpu", torch.float32)
        same = np.array_equal(now, psf_conv(image, psf, "mps", torch.float32), equal_nan=True)
        print(f"  MPS f32 is identical to CPU f32: {same}")
        for label, func in (
            ("CPU f32", lambda: psf_conv(image, psf, "cpu", torch.float32)),
            ("CPU f64", lambda: psf_conv(image, psf, "cpu", torch.float64)),
            ("MPS f32", lambda: psf_conv(image, psf, "mps", torch.float32)),
            ("Metal df64", lambda: run_df64(image)),
            ("MPS ozaki, 3 slices", lambda: run_ozaki(image, 3)),
            ("MPS ozaki, 4 slices", lambda: run_ozaki(image, 4)),
            ("MPS ozaki, 5 slices", lambda: run_ozaki(image, 5)),
        ):
            out, ms = timed(func, 3)
            report(label, ms, accuracy(out, ref))


def bench_median(lib):
    from kbmod.core.stamp_utils import coadd_median

    rng = np.random.default_rng(3)
    T, S, N = 100, 21, 300
    # extract_stamp() returns float64, but the pixels come from float32 images.
    stacks = rng.normal(0, 10, (N, T, S, S)).astype(np.float32).astype(np.float64)
    stacks[rng.random(stacks.shape) < 0.05] = np.nan
    print(f"median: coadds of {N} stacks of {T} stamps of {S}x{S} pixels")
    ref, ms = timed(lambda: np.stack([coadd_median(s) for s in stacks]), 3)
    report("CPU f64, each stack (now)", ms, "reference")

    # torch.sort() on MPS (2.7.1) silently gives wrong results for int64 values over 2^31, so
    # these select the median in a shader. The f64 version compares the bits of the doubles.
    def shader(name, dtype):
        data = stacks.astype(dtype)
        data = mps(data.view(np.int64) if dtype == np.float64 else data)
        out = torch.empty((N, S * S), dtype=data.dtype, device="mps")
        getattr(lib, name)(data, out, T, S * S, threads=(S * S, N))
        return out.cpu().numpy().view(dtype).reshape(N, S, S)

    print("  torch.nanmedian() is not implemented for MPS, so the GPU versions are shaders.")
    for label, func in (
        ("Metal f32", lambda: shader("median_f32", np.float32)),
        ("Metal f64 (as integers)", lambda: shader("median_f64", np.float64)),
    ):
        out, ms = timed(func, 3)
        report(label, ms, f"{np.count_nonzero(out != ref)} of {ref.size} pixels differ")


def bench_sigmag(lib):
    from kbmod.filters.sigma_g_filter import SigmaGClipping

    rng = np.random.default_rng(4)
    N, T = 100_000, 100
    lh = rng.normal(1, 1, (N, T)).astype(np.float32)
    lh[rng.random((N, T)) < 0.1] = np.nan
    clipper = SigmaGClipping(25, 75, 2)
    quantiles = np.array([0.25, 0.5, 0.75])
    print(f"sigmag: {N} light curves x {T} times")

    def simple(device, dtype):
        data = torch.tensor(lh, device=device, dtype=dtype)
        low, med, high = torch.nanquantile(data, torch.tensor(quantiles, device=device, dtype=dtype), dim=1)
        width = clipper.n_sigma * clipper.coeff * (high - low).clamp(min=1e-5)
        valid = torch.isfinite(data) & (data < (med + width)[:, None]) & (data > (med - width)[:, None])
        return valid.cpu().numpy()

    coeff = split_df(clipper.n_sigma * clipper.coeff)
    q = np.stack(split_df(quantiles), axis=1)

    def df64():
        data = mps(lh)
        nan = torch.isnan(data)
        ordered, _ = torch.sort(torch.where(nan, float("inf"), data), dim=1)
        count = (~nan).sum(1).int()
        out = torch.empty((N, T), dtype=torch.uint8, device="mps")
        lib.sigmag_df64(ordered, data, count, mps(q), out, T, float(coeff[0]), float(coeff[1]), threads=N)
        return out.cpu().numpy().astype(bool)

    ref = simple("cpu", torch.float64)
    for label, func in (
        ("CPU f32 (now)", lambda: clipper.compute_clipped_sigma_g_matrix(lh)),
        ("CPU f64", lambda: simple("cpu", torch.float64)),
        ("MPS f32", lambda: simple("mps", torch.float32)),
        ("Metal df64", df64),
    ):
        try:
            out, ms = timed(func, 3)
            report(label, ms, f"{np.count_nonzero(out != ref)} of {ref.size} decisions differ from f64")
        except (RuntimeError, NotImplementedError) as err:
            print(f"  {label:<26s} not possible: {str(err).splitlines()[0][:110]}")


def bench_brightness(lib):
    from kbmod.filters.brightness_filters import score_brightness_candidates

    rng = np.random.default_rng(5)
    N, T = 100_000, 100
    offsets = np.array([0.2, 0.9, 1.0, 1.1, 5.0])
    flux = rng.uniform(5, 500, N)
    var = rng.uniform(50, 200, (N, T)).astype(np.float32)
    sci = (flux[:, None] + rng.normal(0, 1, (N, T)) * np.sqrt(var)).astype(np.float32)
    cand = (flux[:, None] * offsets).astype(np.float32)
    C = len(offsets)
    print(f"brightness: {N} light curves x {T} times x {C} candidates")

    def simple(device, dtype):
        s, v, c = (torch.tensor(a, dtype=dtype, device=device) for a in (sci, var, cand))
        return torch.sum((s[:, :, None] - c[:, None, :]) ** 2 / v[:, :, None], dim=1).cpu().numpy()

    def df64():
        out = torch.empty((N, C, 2), device="mps")
        lib.bright_df64(mps(sci), mps(var), mps(cand), out, T, C, threads=(C, N))
        return out.cpu().numpy()[:, :, 0]

    ref = simple("cpu", torch.float64)
    for label, func in (
        ("CPU f32 (now)", lambda: score_brightness_candidates(sci, var, cand)),
        ("CPU f64", lambda: simple("cpu", torch.float64)),
        ("MPS f32", lambda: simple("mps", torch.float32)),
        ("Metal df64", df64),
    ):
        out, ms = timed(func, 3)
        flips = np.count_nonzero(out.argmin(1) != ref.argmin(1))
        report(label, ms, f"{flips} of {N} choices differ   {accuracy(out, ref)}")


def bench_cnn(lib):
    from kbmod.filters.stamp_filters import MODEL_TYPES, _KBMLModel

    torch.manual_seed(6)
    N = 1000
    print(f"cnn: resnet18 with random weights, {N} stamps of 21x21 pixels")
    model = _KBMLModel(model=MODEL_TYPES["resnet18"](num_classes=2), weights=None, shape=(1, 21, 21)).eval()
    stamps = torch.rand((N, 1, 21, 21))
    stamps /= stamps.sum(dim=(2, 3), keepdim=True)

    def run(device, dtype):
        net = model.to(device=device, dtype=dtype)
        with torch.no_grad():
            return net(stamps.to(device=device, dtype=dtype)).cpu().numpy()

    def ozaki():
        original = torch.nn.Conv2d.forward

        def forward(self, x):
            hi, lo = ozaki_conv2d(x, self.weight, 5, stride=self.stride, padding=self.padding)
            out = hi + lo
            return out if self.bias is None else out + self.bias[None, :, None, None]

        torch.nn.Conv2d.forward = forward
        try:
            return run("mps", torch.float32)
        finally:
            torch.nn.Conv2d.forward = original

    # Move the boundary between the classes to the middle of the outputs, where it is most sensitive.
    out = run("cpu", torch.float64)
    with torch.no_grad():
        model.model.fc.bias[1] -= float(np.median(out[:, 1] - out[:, 0]))
    ref = run("cpu", torch.float64)
    print(f"  stamps in each class: {np.bincount(ref.argmax(1), minlength=2).tolist()}")
    for label, func in (
        ("CPU f32", lambda: run("cpu", torch.float32)),
        ("CPU f64", lambda: run("cpu", torch.float64)),
        ("MPS f32", lambda: run("mps", torch.float32)),
        ("MPS ozaki conv, 5 slices", ozaki),
    ):
        out, ms = timed(func, 3)
        flips = np.count_nonzero(out.argmax(1) != ref.argmax(1))
        err = np.abs(out - ref).max()
        report(label, ms, f"{flips} of {N} classes differ   largest output error {err:.1e}")


if __name__ == "__main__":
    steps = {name[6:]: func for name, func in list(globals().items()) if name.startswith("bench_")}
    library = torch.mps.compile_shader(SHADERS)
    for step in sys.argv[1:] or steps:
        steps[step](library)
