"""Bài 07. Hàm riêng Neumann của -Laplace trên [-1, 1]^3 và nhánh Gaussian dị hướng."""
import pytest

torch = pytest.importorskip("torch")

SRC = "07_Hamiltonian_Quantum_Mechanics/source_code/src/model_sdf.py"


@pytest.fixture(scope="module")
def sdf(load):
    return load(SRC)


@pytest.fixture(scope="module")
def spectral(sdf):
    return sdf.HybridOrGaussianSDF(use_gaussian=False).double()


def test_co_so_truc_chuan(spectral, record_property):
    n = 12  # quy tắc điểm giữa chính xác với tích các cosine bậc < n
    axis = (torch.arange(n, dtype=torch.float64) + .5) * 2 / n - 1
    grid = torch.cartesian_prod(axis, axis, axis)
    _, basis = spectral.eval_spectral(grid)
    gram = basis.T @ basis * (2 / n)**3
    error = (gram - torch.eye(64, dtype=torch.float64)).abs().max().item()
    # norm_const và modes được tạo ở float32.
    assert error < 1e-6
    record_property("Sai số trực chuẩn của 64 mode", f"{error:.1e}")


def test_tri_rieng_va_bien_neumann(spectral):
    torch.manual_seed(0)
    x = (torch.rand(6, 3, dtype=torch.float64) * 2 - 1).requires_grad_()
    for k in range(64):
        value = spectral.eval_spectral(x)[1][:, k]
        grad, = torch.autograd.grad(value.sum(), x, create_graph=True)
        laplace = torch.zeros(6, dtype=torch.float64)
        if grad.requires_grad:
            for d in range(3):
                laplace += torch.autograd.grad(grad[:, d].sum(), x, retain_graph=True)[0][:, d]
        assert torch.allclose(-laplace, spectral.eigvals[k] * value, atol=1e-4), k
    for d in range(3):
        for side in (-1., 1.):
            edge = x.detach().clone()
            edge[:, d] = side
            edge.requires_grad_()
            for k in range(64):
                grad, = torch.autograd.grad(spectral.eval_spectral(edge)[1][:, k].sum(), edge)
                assert grad[:, d].abs().max() < 1e-10


def test_gaussian_khong_doi_khi_quay(sdf):
    torch.manual_seed(1)
    q = torch.randn(20, 4, dtype=torch.float64)
    R = sdf.quat_to_rotmat(q)
    assert torch.allclose(R @ R.mT, torch.eye(3, dtype=torch.float64).expand(20, 3, 3), atol=1e-12)
    assert torch.allclose(torch.linalg.det(R), torch.ones(20, dtype=torch.float64))
    assert torch.allclose(sdf.quat_to_rotmat(-3 * q), R)

    model = sdf.HybridOrGaussianSDF(use_spectral=False, n_gaussians=1).double()
    scale = torch.tensor([.1, .2, .4], dtype=torch.float64)
    with torch.no_grad():
        model.mu.zero_()
        model.weights.fill_(2.)
        model.log_scale[0] = torch.log(torch.expm1(scale - 1e-3))
        model.quat[0] = q[0]
    # Đi một độ lệch chuẩn dọc mỗi trục riêng thì giá trị giảm còn exp(-1/2).
    points = R[0].T * scale[:, None]
    expected = torch.full((3,), 2 * torch.exp(torch.tensor(-.5)).item(), dtype=torch.float64)
    assert torch.allclose(model.eval_anisotropic(points), expected, atol=1e-6)
