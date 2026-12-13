import numpy as np


def solve(x):
    """Implement ReLU Backward from the mathematical contract in README.md."""
    
    arr=np.asarray(x)
    out=np.zeros(arr.shape,dtype=float)
    out[arr>0]=1
    return out
