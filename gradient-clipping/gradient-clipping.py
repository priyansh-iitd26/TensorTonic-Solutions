import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    # converting python list into numpy array
    g = np.array(g)

    # computing l2 norm of g
    l2_norm = np.linalg.norm(g)

    if l2_norm <= max_norm:
        g_clipped = g
    else:
        g_clipped = (max_norm / l2_norm) * g
        
    return g_clipped