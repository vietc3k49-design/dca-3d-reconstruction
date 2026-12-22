"""Bài 07. Hàm riêng Neumann của -Laplace trên [-1, 1]^3 và nhánh Gaussian dị hướng."""
import math

import pytest
import torch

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


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_quay_90_do(sdf, axis):
    q = torch.zeros(1, 4, dtype=torch.float64)
    q[0, 0] = q[0, axis + 1] = 1.  # chưa chuẩn hóa, hàm phải tự chuẩn hóa
    e = torch.eye(3, dtype=torch.float64)
    R = sdf.quat_to_rotmat(q)[0]
    b, c = (axis + 1) % 3, (axis + 2) % 3
    for start, end in ((e[axis], e[axis]), (e[b], e[c]), (e[c], -e[b])):
        assert torch.allclose(R @ start, end, atol=1e-12)


def test_tong_hai_nhanh(sdf):
    """Mode hằng số cộng hai Gaussian khác tâm, độ rộng, trọng số và hướng, đáp án tính tay."""
    model = sdf.HybridOrGaussianSDF(n_gaussians=2).double()
    width = torch.tensor([[.1, .2, .4], [.3, .5, .3]], dtype=torch.float64)
    with torch.no_grad():
        model.alpha[0] = 3.
        model.mu[:] = torch.tensor([[.1, -.2, .3], [-.5, .4, 0.]])
        model.weights[:] = torch.tensor([2., -1.])
        model.log_scale[:] = torch.log(torch.expm1(width - 1e-3))
        model.quat[:] = torch.tensor([[1., 0., 0., 1.], [1., 0., 0., 0.]])
    x = torch.tensor([[.1, -.1, .3], [.3, -.2, .3], [-.5, .9, 0.], [-.2, .1, .1]], dtype=torch.float64)
    # Gaussian đầu quay 90 độ quanh z nên trục x rộng 0,2 và trục y rộng 0,1.
    expected = torch.tensor([2 * math.exp(-.5 * ((a-.1)**2/.04 + (b+.2)**2/.01 + (c-.3)**2/.16))
                             - math.exp(-.5 * ((a+.5)**2/.09 + (b-.4)**2/.25 + c**2/.09))
                             for a, b, c in x.tolist()], dtype=torch.float64)
    total, spectral, gaussian = model(x)
    assert torch.allclose(spectral, torch.full((4,), 3 * 2**-1.5, dtype=torch.float64), atol=1e-6)
    assert torch.allclose(gaussian, expected, atol=1e-6)
    assert torch.allclose(total, 3 * 2**-1.5 + expected, atol=1e-6)


def test_dao_ham_theo_tham_so_va_toa_do(sdf):
    """Mọi tham số học được và tọa độ x (cho pháp tuyến) phải nhận đúng gradient, so với sai phân hữu hạn."""
    torch.manual_seed(2)
    model = sdf.HybridOrGaussianSDF(n_per_axis=2, n_gaussians=3).double()
    names, values = zip(*[(k, (v + .1 * torch.randn_like(v)).detach().requires_grad_())
                          for k, v in model.named_parameters()])
    assert set(names) == {"alpha", "mu", "log_scale", "quat", "weights"}
    x = (torch.rand(5, 3, dtype=torch.float64) * 2 - 1).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x, *p: torch.func.functional_call(model, dict(zip(names, p)), (x,))[0], (x, *values))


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
