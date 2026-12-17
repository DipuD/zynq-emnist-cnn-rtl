import sys, numpy as np, tflite
buf=open(sys.argv[1],'rb').read(); m=tflite.Model.GetRootAsModel(buf,0); g=m.Subgraphs(0)
names={v:k for k,v in vars(tflite.BuiltinOperator).items() if not k.startswith('_')}
def q(i):
    t=g.Tensors(i); qq=t.Quantization()
    if qq is None or qq.ScaleLength()==0: return None
    return dict(scale=qq.ScaleAsNumpy(), zp=qq.ZeroPointAsNumpy(), qdim=qq.QuantizedDimension())
for k in range(g.OperatorsLength()):
    op=g.Operators(k); code=m.OperatorCodes(op.OpcodeIndex())
    n=names.get(max(code.BuiltinCode(),code.DeprecatedBuiltinCode()))
    print('---',k,n)
    for j in range(op.InputsLength()):
        i=op.Inputs(j)
        if i<0: continue
        t=g.Tensors(i); d=q(i); s=[int(x) for x in t.ShapeAsNumpy()]
        print(' in',i,s,'type',t.Type(), (d['scale'][:4],d['zp'][:4],len(d['scale']),d['qdim']) if d else None)
    i=op.Outputs(0); t=g.Tensors(i); d=q(i)
    print(' out',i,[int(x) for x in t.ShapeAsNumpy()],'type',t.Type(),(d['scale'][:2],d['zp'][:2]) if d else None)
    o=op.BuiltinOptions()
    if o is not None:
        for cls in (tflite.Conv2DOptions,tflite.DepthwiseConv2DOptions,tflite.ReducerOptions,tflite.FullyConnectedOptions):
            if op.BuiltinOptionsType()==getattr(tflite.BuiltinOptions,cls.__name__,None) or False:
                pass
        try:
            for cls in (tflite.Conv2DOptions,tflite.DepthwiseConv2DOptions):
                if n in ('CONV_2D','DEPTHWISE_CONV_2D'):
                    x=(tflite.Conv2DOptions if n=='CONV_2D' else tflite.DepthwiseConv2DOptions)(); x.Init(o.Bytes,o.Pos)
                    print(' opts pad',x.Padding(),'stride',x.StrideH(),x.StrideW(),'act',x.FusedActivationFunction(), 'dm',x.DepthMultiplier() if n!='CONV_2D' else '')
                    break
        except Exception as e: print(' opts err',e)
