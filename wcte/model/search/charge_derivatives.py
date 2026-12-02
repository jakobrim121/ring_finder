"""SIMD evaluation of the same charged-particle response and its path gradient."""
import ctypes
from functools import lru_cache
import numpy as np
from integration import integrate as scalar
from lookup import COEFFICIENTS, COUNT, LOW, STEP
from wctering.receiver.build import ARRAY, load_library


@lru_cache(maxsize=1)
def kernel():
    library=load_library(("charge_derivatives.c",),vector_math=True)
    if library is None:return None
    check=library.charged_jacobian
    check.argtypes=[ctypes.c_size_t,ctypes.c_size_t,*([ARRAY]*12),ctypes.c_size_t,
                    ctypes.c_double,ctypes.c_double,ARRAY,ARRAY]
    check.restype=None
    return check


def integrate(positions,normals,x,nodes,weights,path,emission):
    fn=kernel()
    if fn is None:return scalar(positions,normals,x,nodes,weights,path,emission)
    widths=12.*np.sqrt(emission[:,6])
    edges=np.column_stack([np.cos(np.minimum(np.pi,emission[:,0]+widths)),
                           np.cos(np.maximum(0.,emission[:,0]-widths))])
    value=np.empty(len(positions));jac=np.empty((len(positions),12))
    data=(positions,normals,x,nodes,weights,*path,emission,edges,COEFFICIENTS)
    fn(len(positions),len(nodes),*(np.ascontiguousarray(a,dtype=np.float64) for a in data),
       COUNT,LOW,STEP,value,jac)
    return value,jac
