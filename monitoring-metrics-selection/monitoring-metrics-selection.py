import numpy as np

def compute_monitoring_metrics(system_type: str, y_true: list, y_pred: list) -> dict:
    """
    Returns a dictionary of metrics.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    if system_type == "classification":
        
        tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
        tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
        fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
        fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))

        # accuracy
        if y_true.shape[0] == 0:
            accuracy = 0.0
        else:  
            accuracy = (tp + tn) / len(y_true)

        # precision
        if (tp + fp) == 0:
            precision = 0.0
        else: 
            precision = tp / (tp + fp)

        # recall
        if (tp + fn) == 0:
            recall = 0.0
        else:
            recall = tp / (tp + fn)

        # f1
        if (precision + recall) == 0:
            f1 = 0.0
        else:
            f1 = (2 * precision * recall) / (precision + recall)

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

    elif system_type == "regression":

        # mae and rmse
        if y_true.shape[0] == 0:
            return {
                "mae": 0.0,
                "rmse": 0.0
            }

        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

        return {
            "mae": mae,
            "rmse": rmse
        }

    else:
        sorted_indices = sorted(range(len(y_pred)), key=lambda k: y_pred[k], reverse=True)
        sorted_labels = [y_true[i] for i in sorted_indices]

        # precision_at_3: out of the top 3 items, how many were actually good
        precision_at_3 = sum(sorted_labels[:3]) / 3.0

        # recall_at_3: how many good items were in top 3 out of total good items
        if sum(y_true) == 0:
            recall_at_3 = 0.0
        else:
            recall_at_3 = sum(sorted_labels[:3]) / sum(y_true)

        return {
            "precision_at_3": precision_at_3,
            "recall_at_3": recall_at_3
        }