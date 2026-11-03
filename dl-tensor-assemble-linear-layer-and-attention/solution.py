import numpy as np


def init_linear_params(
    rng: np.random.Generator,
    in_features: int,
    out_features: int,
    device: str = "cpu"
) -> dict:

    # Step 1: He initialization
    w = rng.normal(
        0.0,
        np.sqrt(2.0 / in_features),
        (in_features, out_features)
    )

    # Step 2: Convert weights to float32
    w = w.astype(np.float32)

    # Step 3: Initialize bias
    b = np.zeros(out_features, dtype=np.float32)

    # Step 4: Create tensor records
    w_record = {
        "data": w,
        "device": device,
        "requires_grad": True
    }

    b_record = {
        "data": b,
        "device": device,
        "requires_grad": True
    }

    return {"W": w_record, "b": b_record}


def linear_forward(x: dict, params: dict) -> dict:

    # Step 1: Extract data
    x_data = x["data"]
    w_data = params["W"]["data"]
    b_data = params["b"]["data"]

    # Step 2: Check device compatibility
    if (
        x["device"] != params["W"]["device"]
        or x["device"] != params["b"]["device"]
    ):
        raise ValueError("Data in different devices")

    # Step 3: Check dimension compatibility
    if x_data.shape[-1] != w_data.shape[0]:
        raise ValueError("Dimension mismatch")

    # Step 4: Linear operation
    output = x_data @ w_data + b_data

    # Step 5: Calculate requires_grad
    requires_grad = (
        x["requires_grad"]
        or params["W"]["requires_grad"]
        or params["b"]["requires_grad"]
    )

    # Step 6: Return new record
    return {
        "data": output,
        "device": x["device"],
        "requires_grad": requires_grad
    }


def attention_weights(q: np.ndarray, k: np.ndarray) -> np.ndarray:

    # Step 1: Check dimensions
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must have the same last dimension")

    # Step 2: Calculate scaled dot-product scores
    d = q.shape[-1]
    scores = (q @ k.T) / np.sqrt(d)

    # Step 3: Subtract maximum of each row
    row_max = np.max(scores, axis=1)[:, np.newaxis]
    scores = scores - row_max

    # Step 4: Apply exponential
    exp_scores = np.exp(scores)

    # Step 5: Calculate row-wise softmax
    row_sum = np.sum(exp_scores, axis=1)[:, np.newaxis]
    weights = exp_scores / row_sum

    return weights
