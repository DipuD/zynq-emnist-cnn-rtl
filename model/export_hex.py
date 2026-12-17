"""Export per-layer weights/params and golden tensors as $readmemh hex files for the RTL testbenches."""
import os, glob, json, numpy as np
from ref_model import *
M = Model(); out = '../hw/mem'; os.makedirs(out, exist_ok=True)
def hx(a, bits, path):
    a = np.asarray(a).astype(np.int64).flatten() & ((1 << bits) - 1)
    open(path, 'w').write('\n'.join(format(int(v), '0%dx' % ((bits + 3) // 4)) for v in a) + '\n')
info = {}
for k, dw in ((1, False), (2, True), (3, False), (4, True), (5, False)):
    P = conv_params(M, k, dw); n = f'L{k}'
    w = P['w']                                   # conv OHWI, dw 1HWO -> store as [out_ch][ky][kx][in_ch] / [ch][ky][kx]
    if dw: w = np.transpose(w[0], (2, 0, 1))
    hx(w, 8, f'{out}/{n}_weights.hex'); hx(P['b'], 32, f'{out}/{n}_bias.hex')
    hx(P['mult'], 32, f'{out}/{n}_mult.hex'); hx(P['shift'], 8, f'{out}/{n}_shift.hex')
    info[n] = dict(kind='depthwise' if dw else 'conv', w_shape=list(w.shape), stride=P['stride'], same_pad=P['same'],
                   in_offset=P['in_off'], out_offset=P['out_off'], clamp=[P['lo'], P['hi']],
                   mult_range=[int(P['mult'].min()), int(P['mult'].max())], shift_range=[int(P['shift'].min()), int(P['shift'].max())],
                   bias_absmax=int(abs(P['b']).max()))
# accumulator ranges and golden vectors (first 8 images)
accmax = {f'L{k}': 0 for k in range(1, 6)}
for d in sorted(glob.glob('golden/img*'))[:100]:
    x = np.fromfile(d + '/t00.bin', np.uint8).reshape(28, 28, 1); t = run(M, x)
    prev = {1: 14, 2: 15, 3: 16, 4: 17, 5: 18}
    for k, dw in ((1, False), (2, True), (3, False), (4, True), (5, False)):
        _, acc = conv2d(t[prev[k]], conv_params(M, k, dw), dw); accmax[f'L{k}'] = max(accmax[f'L{k}'], int(abs(acc).max()))
for n in accmax: info[n]['acc_absmax_100imgs'] = accmax[n]; info[n]['acc_bits_needed'] = int(accmax[n]).bit_length() + 1
tid = {1: (14, 15), 2: (15, 16), 3: (16, 17), 4: (17, 18), 5: (18, 19)}
for d in sorted(glob.glob('golden/img*'))[:8]:
    i = int(os.path.basename(d)[3:6])
    for k, (a, b) in tid.items():
        hx(np.fromfile(f'{d}/t{a:02d}.bin', np.int8), 8, f'{out}/L{k}_in_img{i}.hex'); hx(np.fromfile(f'{d}/t{b:02d}.bin', np.int8), 8, f'{out}/L{k}_out_img{i}.hex')
json.dump(info, open(f'{out}/layers.json', 'w'), indent=1)
for n, v in info.items(): print(n, v['kind'], v['w_shape'], 'stride', v['stride'], 'pad', 'SAME' if v['same_pad'] else 'VALID', 'in_off', v['in_offset'], 'out_off', v['out_offset'], 'acc bits', v['acc_bits_needed'], 'mult', v['mult_range'], 'shift', v['shift_range'])

# ---- slot 6: MEAN (7x7) + FULLY_CONNECTED ----
op, ins, outi = M.layer(6); isc, izp = M.q(ins[0]); osc, ozp = M.q(outi)
mm, ms = quantize_multiplier(float(isc[0]) / float(osc[0])); n = 49
sh = min(n.bit_length() - 1, 32); sh = min(sh, 31 + ms); mm_adj = int((int(mm) << sh) // n); ms_adj = ms - sh
op, ins, outi = M.layer(7); isc2, izp2 = M.q(ins[0]); osc2, ozp2 = M.q(outi); fsc, _ = M.q(ins[1])
fw = M.data(ins[1], np.int8); fb = M.data(ins[2], np.int32); fm, fs = quantize_multiplier(float(isc2[0]) * float(fsc[0]) / float(osc2[0]))
hx(fw, 8, f'{out}/L6_fc_weights.hex'); hx(fb, 32, f'{out}/L6_fc_bias.hex')
info['L6'] = dict(kind='mean7x7+fc', mean_input_zp=int(izp[0]), mean_output_zp=int(ozp[0]), mean_mult_adjusted=mm_adj, mean_shift_adjusted=int(ms_adj),
                  mean_num_elements=n, fc_weight_shape=list(fw.shape), fc_input_zp=int(izp2[0]), fc_output_zp=int(ozp2[0]), fc_mult=int(fm), fc_shift=int(fs),
                  clamp=[-128, 127], note='mean: s=sum(x)-zp*49; q=MBQM(s,mult_adj,shift_adj)+out_zp ; fc: acc=sum(w*(x-zp))+bias; q=MBQM(acc,fc_mult,fc_shift)+fc_out_zp')
for d in sorted(glob.glob('golden/img*'))[:8]:
    i = int(os.path.basename(d)[3:6])
    hx(np.fromfile(f'{d}/t19.bin', np.int8), 8, f'{out}/L6_in_img{i}.hex'); hx(np.fromfile(f'{d}/t21.bin', np.int8), 8, f'{out}/L6_out_img{i}.hex')
json.dump(info, open(f'{out}/layers.json', 'w'), indent=1)
print('L6', info['L6'])
