from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    x = np.array(x)
    
    # mean
    mean = np.mean(x)
    
    # median
    median = np.percentile(x, 50)
    
    # mode
    values, counts = np.unique(x, return_counts=True)
    
    mode = None
    max_freq = float('-inf')
    
    for value, count in zip(values, counts):
        if count > max_freq:
            max_freq = count
            mode = value

    return {
        "mean": mean,
        "median": median,
        "mode": mode
    }