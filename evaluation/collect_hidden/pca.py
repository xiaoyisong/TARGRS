import torch
import torch.nn as nn
import torch.nn.functional as F


def svd_flip(u, v):
    
    max_abs_idx = torch.argmax(torch.abs(u), dim=1)  
    max_abs_idx = max_abs_idx.unsqueeze(1)  
    signs = torch.sign(torch.gather(u, dim=1, index=max_abs_idx)) 
    u *= signs
    
    v *= signs.transpose(1, 2)  
    return u, v

class PCA(nn.Module):
    def __init__(self, n_components):
        super().__init__()
        self.n_components = n_components

    @torch.no_grad()
    def fit(self, X):
        if X.ndim == 2:
            n, d = X.size()
            X = X.unsqueeze(0)
        elif X.ndim == 3:
            _, n, d = X.size()
        if self.n_components is not None:
            d = min(self.n_components, d)
        self.register_buffer("mean_", X.mean(1, keepdim=True))
        Z = X - self.mean_ # center
        U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
        Vt = Vh
        U, Vt = svd_flip(U, Vt)
        self.register_buffer("components_", Vt[:,:d])

        explained_variance = (S ** 2) / (n - 1)  
        total_variance = explained_variance.sum(dim=-1, keepdim=True) 
        explained_variance_ratio = explained_variance / total_variance  
        self.register_buffer("explained_variance_", explained_variance)
        self.register_buffer("explained_variance_ratio_", explained_variance_ratio)
        
        return self

    def forward(self, X):
        return self.transform(X)

    def transform(self, X):
        assert hasattr(self, "components_"), "PCA must be fit before use."
        return torch.matmul(X - self.mean_, self.components_.transpose(-2, -1))

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, Y):
        assert hasattr(self, "components_"), "PCA must be fit before use."
        return torch.matmul(Y, self.components_) + self.mean_





