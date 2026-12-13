# ReLU Backward

Beginner | problemset | dl-core | activation-functions

Compute the derivative mask of ReLU: $1$ where the input is strictly positive and $0$ elsewhere (including at $0$).

Implement `solve(x)`.

**Returns.** Return a float NumPy array of `0.0` and `1.0` with the same shape as `x`.

### Examples

**Example 1**

Input:

```python
solve([-2, 0, 3])
```

Output:

```text
[0.0, 0.0, 1.0]
```

**Example 2**

Input:

```python
solve([[1.0, -1.0], [0.5, 0.0]])
```

Output:

```text
[[1.0, 0.0], [1.0, 0.0]]
```
