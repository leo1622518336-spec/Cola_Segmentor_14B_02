import numpy as np

def pool(arrays,joint):
    z=np.stack(arrays)
    return np.column_stack((z.mean(0),z[:,:,0].std(0),z[:,:,-1].std(0),*([joint] if joint is not None else [])))
