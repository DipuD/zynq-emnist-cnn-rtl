"""Per-layer MAC / parameter count for the st_emnist_cnn int8 model.
Usage: python3 layer_macs.py path/to/model.tflite"""
import sys, numpy as np, tflite
buf = open(sys.argv[1], 'rb').read()
m = tflite.Model.GetRootAsModel(buf, 0)
g = m.Subgraphs(0)
names = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith('_')}
def shape(i): return [int(x) for x in g.Tensors(i).ShapeAsNumpy()]
rows, tot = [], 0
for k in range(g.OperatorsLength()):
    op = g.Operators(k); code = m.OperatorCodes(op.OpcodeIndex())
    name = names.get(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()), '?')
    ins = [op.Inputs(j) for j in range(op.InputsLength())]
    out = shape(op.Outputs(0)); macs = 0; params = 0
    if name == 'CONV_2D':
        w = shape(ins[1]); macs = int(np.prod(out)) * w[1]*w[2]*w[3]; params = int(np.prod(w))
    elif name == 'DEPTHWISE_CONV_2D':
        w = shape(ins[1]); macs = int(np.prod(out)) * w[1]*w[2]; params = int(np.prod(w))
    elif name == 'FULLY_CONNECTED':
        w = shape(ins[1]); macs = w[0]*w[1]; params = int(np.prod(w))
    tot += macs
    rows.append((k, name, shape(ins[0]), out, macs, params))
print(f"{'#':>2} {'op':<18} {'input':<18} {'output':<18} {'MACs':>10} {'%':>6} {'weights':>8}")
for k, n, i, o, mc, p in rows:
    print(f"{k:>2} {n:<18} {str(i):<18} {str(o):<18} {mc:>10} {100*mc/tot if tot else 0:>5.1f}% {p:>8}")
print("total MACs:", tot)
