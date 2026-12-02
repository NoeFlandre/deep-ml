import torch

def calculate_eigenvalues(matrix: torch.Tensor) -> torch.Tensor:
    """
    Compute eigenvalues of a 2x2 matrix using PyTorch.
    Input: 2x2 tensor; Output: 1-D tensor with the two eigenvalues in descending order (highest to lowest).
    """
    m = torch.as_tensor(matrix, dtype=torch.float32)

    a = m[0, 0]
    b = m[0, 1]
    c = m[1, 0]
    d = m[1, 1]

    det = a*d - b*c
    trace = a + d

    # The characteristic equation is L**2 -trace*L + det = 0
    # Let's rewrite it as A*x**2 + B*x + C = 0
    # The discriminant to such an equation is B**2 -4AC
    # So in our case the discriminant is trace**2 -4*det

    discriminant = trace**2 - 4*det
    L1 = (trace + torch.sqrt(discriminant)) / 2
    L2 = (trace - torch.sqrt(discriminant)) / 2 

    return torch.tensor([L1, L2])
