"""Bit-exact int8 reference of st_emnist_cnn (TFLM reference kernels, gemmlowp double rounding).
Verified against tensors dumped from the real TFLM build (golden/).  Usage: python3 ref_model.py"""
import math, os, glob, numpy as np, tflite
MODEL = '../dnn_code/project_dnns_cpp_code/project_dnns_cpp_code/st_emnist_cnn/st_mnistv1_28_tfs_int8.tflite'
I64 = np.int64

def srdhm(a, b):                     # gemmlowp SaturatingRoundingDoublingHighMul (a: int array, b: int array/scalar)
    a = np.asarray(a, I64); b = np.asarray(b, I64)
    ab = a * b
    q = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    r = np.where(q >= 0, q >> 31, -((-q) >> 31))
    r = np.where((a == -(1 << 31)) & (b == -(1 << 31)), (1 << 31) - 1, r)
    return r
def rdpot(x, e):                     # RoundingDivideByPOT
    x = np.asarray(x, I64); e = np.asarray(e, I64)
    mask = (I64(1) << e) - 1
    rem = x & mask
    thr = (mask >> 1) + (x < 0).astype(I64)
    return (x >> e) + (rem > thr).astype(I64)
def mbqm(x, mult, shift):            # MultiplyByQuantizedMultiplier (32-bit variant)
    shift = np.asarray(shift, I64)
    ls = np.where(shift > 0, shift, 0); rs = np.where(shift > 0, 0, -shift)
    return rdpot(srdhm(np.asarray(x, I64) * (I64(1) << ls), mult), rs)
def quantize_multiplier(d):
    if d == 0: return 0, 0
    q, s = math.frexp(d)
    qf = int(math.floor(q * (1 << 31) + 0.5))
    if qf == (1 << 31): qf //= 2; s += 1
    if s < -31: s, qf = 0, 0
    if s > 30: s, qf = 30, (1 << 31) - 1
    return qf, s

class Model:
    def __init__(self, path=MODEL):
        self.m = tflite.Model.GetRootAsModel(open(path, 'rb').read(), 0); self.g = self.m.Subgraphs(0)
    def q(self, i):
        qq = self.g.Tensors(i).Quantization()
        return qq.ScaleAsNumpy().astype(np.float32), qq.ZeroPointAsNumpy().astype(np.int64)
    def data(self, i, dtype):
        t = self.g.Tensors(i); b = self.m.Buffers(t.Buffer()).DataAsNumpy()
        return np.frombuffer(bytes(b), dtype=dtype).reshape([int(x) for x in t.ShapeAsNumpy()])
    def layer(self, k):               # returns dict of params for op k
        op = self.g.Operators(k); ins = [op.Inputs(j) for j in range(op.InputsLength())]; out = op.Outputs(0)
        return op, ins, out

def act_range(act, scale, zp):       # fused activation -> clamp range
    lo, hi = -128, 127
    if act == 1:  lo = max(lo, int(zp) + int(np.float32(0.0) / scale + 0))      # RELU
    if act == 3:
        lo = max(lo, int(zp)); hi = min(hi, int(zp) + int(np.round(np.float32(6.0) / scale)))
    return lo, hi

def pad_same(n, k, s):
    o = -(-n // s); tot = max((o - 1) * s + k - n, 0); return o, tot // 2

def conv_params(M, k, depthwise):
    op, ins, out = M.layer(k)
    isc, izp = M.q(ins[0]); osc, ozp = M.q(out); fsc, _ = M.q(ins[1])
    w = M.data(ins[1], np.int8).astype(I64); b = M.data(ins[2], np.int32).astype(I64)
    o = op.BuiltinOptions(); X = (tflite.DepthwiseConv2DOptions if depthwise else tflite.Conv2DOptions)(); X.Init(o.Bytes, o.Pos)
    mult, shift = zip(*[quantize_multiplier(float(isc[0]) * float(f) / float(osc[0])) for f in fsc])
    lo, hi = act_range(X.FusedActivationFunction(), osc[0], ozp[0])
    return dict(w=w, b=b, mult=np.array(mult, I64), shift=np.array(shift, I64), in_off=-int(izp[0]), out_off=int(ozp[0]),
                lo=lo, hi=hi, stride=X.StrideH(), same=(X.Padding() == 0))

def conv2d(x, P, depthwise=False):   # x: [H,W,C] int8 ; weights OHWI (conv) / 1HWO (depthwise)
    H, W, C = x.shape; w = P['w']; s = P['stride']
    kh, kw = (w.shape[1], w.shape[2])
    if P['same']: oh, ph = pad_same(H, kh, s); ow, pw = pad_same(W, kw, s)
    else: oh, ph = (H - kh) // s + 1, 0; ow, pw = (W - kw) // s + 1, 0
    xo = x.astype(I64) + P['in_off']                       # offset domain: padding contributes 0
    xp = np.zeros((H + 2 * kh, W + 2 * kw, C), I64); xp[kh:kh + H, kw:kw + W] = xo
    cout = w.shape[3] if depthwise else w.shape[0]
    acc = np.zeros((oh, ow, cout), I64)
    for y in range(oh):
        for xx in range(ow):
            for fy in range(kh):
                for fx in range(kw):
                    iy, ix = y * s - ph + fy, xx * s - pw + fx
                    v = xp[kh + iy, kw + ix]                  # [C]
                    if depthwise: acc[y, xx] += v * w[0, fy, fx]
                    else: acc[y, xx] += w[:, fy, fx, :] @ v
    acc += P['b']
    out = mbqm(acc, P['mult'], P['shift']) + P['out_off']
    return np.clip(out, P['lo'], P['hi']).astype(np.int8), acc

def mean_hw(M, x):
    op, ins, out = M.layer(6); isc, izp = M.q(ins[0]); osc, ozp = M.q(out)
    mult, shift = quantize_multiplier(float(isc[0]) / float(osc[0]))
    n = x.shape[0] * x.shape[1]; sh = min(63 - (n.bit_length() - 1) - 0, 0)  # placeholder (replaced below)
    sh = min(n.bit_length() - 1, 32); sh = min(sh, 31 + shift)
    mult = int((int(mult) << sh) // n); shift = shift - sh
    s = x.astype(I64).sum(axis=(0, 1)) - int(izp[0]) * n
    return np.clip(mbqm(s, mult, shift) + int(ozp[0]), -128, 127).astype(np.int8)

def fc(M, x):
    op, ins, out = M.layer(7); isc, izp = M.q(ins[0]); osc, ozp = M.q(out); fsc, _ = M.q(ins[1])
    w = M.data(ins[1], np.int8).astype(I64); b = M.data(ins[2], np.int32).astype(I64)
    mult, shift = quantize_multiplier(float(isc[0]) * float(fsc[0]) / float(osc[0]))
    acc = w @ (x.astype(I64) - int(izp[0])) + b
    return np.clip(mbqm(acc, mult, shift) + int(ozp[0]), -128, 127).astype(np.int8)

def run(M, img_u8):                  # img_u8: [28,28,1] uint8 -> dict of all tensors
    t = {}
    isc, izp = M.q(0); osc, ozp = M.q(14)
    # QUANTIZE: uint8 -> int8 (same scale, zp 127 -> -1): q = round(x*isc/osc)+ozp
    t[14] = np.clip(np.round(img_u8.astype(np.float64) - int(izp[0])) * float(isc[0]) / float(osc[0]) + int(ozp[0]), -128, 127).astype(np.int8)
    t[15], _ = conv2d(t[14], conv_params(M, 1, False))
    t[16], _ = conv2d(t[15], conv_params(M, 2, True), True)
    t[17], _ = conv2d(t[16], conv_params(M, 3, False))
    t[18], _ = conv2d(t[17], conv_params(M, 4, True), True)
    t[19], _ = conv2d(t[18], conv_params(M, 5, False))
    t[20] = mean_hw(M, t[19]); t[21] = fc(M, t[20])
    return t

if __name__ == '__main__':
    M = Model(); bad = 0; cnt = 0
    for d in sorted(glob.glob('golden/img*'))[:int(os.environ.get('N', 10))]:
        x = np.fromfile(d + '/t00.bin', np.uint8).reshape(28, 28, 1)
        t = run(M, x)
        for i, v in t.items():
            g = np.fromfile(f'{d}/t{i:02d}.bin', np.int8).reshape(v.shape); cnt += 1
            if not np.array_equal(g, v):
                bad += 1; print('MISMATCH', d, 'tensor', i, 'diff elems', int((g != v).sum()), 'of', g.size)
    print('checked', cnt, 'tensors, mismatches:', bad)
