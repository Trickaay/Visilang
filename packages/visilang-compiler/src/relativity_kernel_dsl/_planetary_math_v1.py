"""Bounded planetary math signatures and finite binary32 reference semantics.

This candidate profile adds no general intrinsic passthrough. Native GLSL uses
the named builtins; reference domain checks are not GPU runtime checks.
"""
import math
from . import _ir_model as M

PROFILE = 'planetary-math/v1'
NAMES = frozenset(('fract','floor','mix','sin','cos','abs','smoothstep','pow','atan2'))

def result_type(name, types):
    if name == 'fract' and types in ((M.F32,), (M.VEC3,)):return types[0]
    if name == 'floor' and types in ((M.F32,), (M.VEC3,)):return types[0]
    if name == 'mix' and types in ((M.F32,M.F32,M.F32),(M.VEC3,M.VEC3,M.F32)):return types[0]
    if name in ('sin','cos','abs') and types == (M.F32,):return M.F32
    if name == 'smoothstep' and types == (M.F32,M.F32,M.F32):return M.F32
    if name == 'pow' and types == (M.F32,M.F32):return M.F32
    if name == 'atan2' and types == (M.F32,M.F32):return M.F32
    return None

def evaluate(name, args, target, f32):
    """Called only after typed IR validation. f32 enforces finite rounding."""
    if name not in NAMES:raise ValueError('unknown planetary intrinsic')
    for value in args:
        for lane in value if type(value) is tuple else (value,):
            if type(lane) is not float or not math.isfinite(lane):raise ValueError('planetary reference requires finite f32')
    if name in ('fract','floor'):
        def one(x):return f32(x-math.floor(x)) if name=='fract' else f32(math.floor(x))
        return tuple(one(x) for x in args[0]) if target==M.VEC3 else one(args[0])
    if name=='mix':
        x,y,a=args
        def one(x,y):return f32(f32(x*f32(1.0-a))+f32(y*a))
        return tuple(one(u,v) for u,v in zip(x,y)) if target==M.VEC3 else one(x,y)
    if name=='sin':return f32(math.sin(args[0]))
    if name=='cos':return f32(math.cos(args[0]))
    if name=='abs':return f32(abs(args[0]))
    if name=='smoothstep':
        low,high,x=args
        if not low<high:raise ValueError('smoothstep requires edge0 < edge1')
        t=f32(min(max(f32(f32(x-low)/f32(high-low)),0.0),1.0))
        return f32(f32(t*t)*f32(3.0-f32(2.0*t)))
    if name=='atan2':
        # atan2(y, x): first arg numerator, second denominator (C/GLSL order).
        # The origin is the one true singularity; reject it rather than invent a
        # value GLSL's native atan(0, 0) does not define. Every other finite pair,
        # including a single zero component, is well defined.
        y,x=args
        if x==0.0 and y==0.0:raise ValueError('atan2 undefined at the origin (0, 0)')
        return f32(math.atan2(y,x))
    x,y=args
    if x<0.0 or (x==0.0 and y<=0.0):raise ValueError('pow outside nonnegative-base domain')
    return f32(math.pow(x,y))
