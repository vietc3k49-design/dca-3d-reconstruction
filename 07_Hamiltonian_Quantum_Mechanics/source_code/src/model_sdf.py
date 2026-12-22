import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Chuyển quaternion (B, 4) -> ma trận xoay (B, 3, 3)."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1),
    ], dim=-2)


class HybridOrGaussianSDF(nn.Module):
    """
    Mô hình lai: f(x) = sum_k alpha_k * phi_k(x) + sum_i w_i * exp(-0.5 * d_i(x)^2)
    trong đó phi_k là hệ hàm riêng trực chuẩn trên L^2([-1, 1]^3) của -Laplacian
    với điều kiện biên Neumann thuần nhất:
        phi_m(x) = c_m * prod_{d=1}^3 cos(m_d * pi * (x_d + 1) / 2)
        c_m = 2^(-count(m_d == 0) / 2)
    """

    def __init__(
        self,
        use_spectral: bool = True,
        use_gaussian: bool = True,
        n_per_axis: int = 4,
        n_gaussians: int = 192,
    ):
        super().__init__()
        if not use_spectral and not use_gaussian:
            raise ValueError("Phải bật ít nhất một trong hai nhánh: use_spectral hoặc use_gaussian.")
        self.use_spectral = use_spectral
        self.use_gaussian = use_gaussian

        if use_spectral:
            grid = torch.meshgrid(
                torch.arange(n_per_axis, dtype=torch.float32),
                torch.arange(n_per_axis, dtype=torch.float32),
                torch.arange(n_per_axis, dtype=torch.float32),
                indexing="ij",
            )
            modes = torch.stack(grid, dim=-1).reshape(-1, 3)
            zero_count = (modes == 0).sum(dim=-1).to(torch.float32)
            norm_const = torch.pow(2.0, -0.5 * zero_count)
            self.register_buffer("modes", modes)
            self.register_buffer("norm_const", norm_const)
            self.register_buffer("eigvals", (math.pi ** 2 / 4.0) * (modes ** 2).sum(dim=-1))
            self.alpha = nn.Parameter(torch.zeros(modes.shape[0]))
        else:
            self.alpha = None

        if use_gaussian and n_gaussians > 0:
            self.mu = nn.Parameter(torch.empty(n_gaussians, 3).uniform_(-0.65, 0.65))
            self.log_scale = nn.Parameter(torch.full((n_gaussians, 3), -1.4))
            q_init = torch.zeros(n_gaussians, 4)
            q_init[:, 0] = 1.0
            self.quat = nn.Parameter(q_init)
            self.weights = nn.Parameter(torch.zeros(n_gaussians))
        else:
            self.mu = None
            self.log_scale = None
            self.quat = None
            self.weights = None

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def eval_spectral(self, x: torch.Tensor):
        u = (x + 1.0) * (math.pi / 2.0)
        c = torch.cos(u[:, None, :] * self.modes[None, :, :])
        basis = c.prod(dim=-1) * self.norm_const[None, :]
        return basis @ self.alpha, basis

    def eval_anisotropic(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_gaussian or self.mu is None:
            return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        scales = F.softplus(self.log_scale) + 1e-3
        rot = quat_to_rotmat(self.quat)
        inv_var = 1.0 / (scales ** 2)
        diff = x[:, None, :] - self.mu[None, :, :]
        local = torch.einsum("pni,nij->pnj", diff, rot)
        mahalanobis_sq = (local ** 2 * inv_var[None, :, :]).sum(dim=-1)
        gauss = torch.exp(-0.5 * mahalanobis_sq)
        return gauss @ self.weights

    def forward(self, x: torch.Tensor):
        f_aniso = self.eval_anisotropic(x)
        if not self.use_spectral:
            return f_aniso, None, f_aniso
        f_spec, _ = self.eval_spectral(x)
        if not self.use_gaussian:
            return f_spec, f_spec, None
        return f_spec + f_aniso, f_spec, f_aniso
