import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # convert 1D lists to numpy arrays
    a = np.array(a)
    b = np.array(b)

    # computing l2 norm using numpy
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    # computing similarity
    return (np.dot(a.T, b) / (norm_a * norm_b))