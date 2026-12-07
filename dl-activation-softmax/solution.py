
import numpy as np


def softmax_forward(x: np.ndarray) -> np.ndarray:
    """
    Softmax over the last axis with numerical stability.
    """
    # Subtract maximum value along the last axis
    x_shifted = x - np.max(x, axis=-1, keepdims=True)

    # Exponentiate
    exp_x = np.exp(x_shifted)

    # Normalize
    output = exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    return output


def softmax_backward(grad_output: np.ndarray,
                     output: np.ndarray) -> np.ndarray:
    """
    Computes the vector-Jacobian product for softmax.
    """

    # Weighted sum along the last axis
    dot_product = np.sum(grad_output * output,
                         axis=-1, keepdims=True)

    # Gradient with respect to input
    grad_input = output * (grad_output - dot_product)

    return grad_input
