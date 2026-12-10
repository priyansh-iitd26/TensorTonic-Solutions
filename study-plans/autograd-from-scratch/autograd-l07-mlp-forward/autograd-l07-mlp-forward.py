import torch

def mlp_forward(inputs: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns the final output tensor and a list of layer-output tensors.
    """
    layer_outputs = []
    h = inputs
    
    for w, b in zip(weights, biases):
        # re-assigning the layer's output back to h
        h = torch.tanh(torch.matmul(w, h) + b)
        layer_outputs.append(h)

    # final output tensor is stored in `h` after loop ends
    return (h, layer_outputs)