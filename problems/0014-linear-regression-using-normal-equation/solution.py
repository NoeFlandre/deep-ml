import torch

def linear_regression_normal_equation(X, y) -> torch.Tensor:
    """
    Solve linear regression via the normal equation using PyTorch.
    X: Tensor or convertible of shape (m,n); y: shape (m,) or (m,1).
    Returns a 1-D tensor of length n, rounded to 4 decimals.
    """
    X = torch.as_tensor(X, dtype=torch.float)
    y = torch.as_tensor(y, dtype=torch.float).reshape(-1,1)
    
    X_t = X.T
    XTX = torch.matmul(X_t, X)
    XTy = torch.matmul(X_t, y)
    XTXinv = torch.linalg.inv(XTX)

    theta = torch.matmul(XTXinv, XTy)
    return theta

