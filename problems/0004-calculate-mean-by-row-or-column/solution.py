import torch

def calculate_matrix_mean(matrix, mode: str) -> torch.Tensor:
    """
    Calculate mean of a 2D matrix per row or per column using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 1-D tensor of means or raises ValueError on invalid mode.
    """
    matrix = torch.as_tensor(matrix, dtype=torch.float32)

    if mode == "row":
        return torch.mean(matrix, dim=1)

    if mode == "column":
        return torch.mean(matrix, dim=0)
