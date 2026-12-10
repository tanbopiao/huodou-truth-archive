import numpy as np

class DragonParticleUnitary:
    """
    龙粒子酉算子数字化实现
    底层：QR分解生成保范酉矩阵，作为最小演化单元驱动希尔伯特态跃迁
    """
    def __init__(self, space_dim: int, seed: int = None):
        self.dim = space_dim
        self.rng = np.random.default_rng(seed)

    def generate_unitary(self) -> np.ndarray:
        """
        生成龙粒子酉算子 U
        步骤：随机复矩阵 → QR正交分解 → 取Q为酉矩阵
        满足性质 U† @ U = I，保内积、保模长
        """
        # 生成复数随机矩阵（希尔伯特空间复数域）
        rand_mat = self.rng.normal(size=(self.dim, self.dim)) + 1j * self.rng.normal(size=(self.dim, self.dim))
        # QR正交分解
        Q, R = np.linalg.qr(rand_mat)
        U = Q
        # 校验酉算子特性（可选校验）
        identity = np.eye(self.dim, dtype=np.complex128)
        assert np.allclose(U.conj().T @ U, identity, atol=1e-10), "龙粒子酉矩阵生成失败，不满足酉条件"
        return U

    def evolve_state(self, psi: np.ndarray, U: np.ndarray) -> np.ndarray:
        """
        单步态矢量演化：|ψ⟩_{t+1} = U |ψ⟩_t
        psi: 希尔伯特空间复数态矢量 (dim,)
        """
        psi_next = U @ psi
        return psi_next


def tensor_couple_subspace(psi_list: list[np.ndarray]) -> np.ndarray:
    """
    多重子空间张量耦合，对应 np.kron 张量积
    输入：多个独立子空间态矢量 [ψ1, ψ2, ψ3...]
    输出：高阶耦合张量场态
    """
    total_psi = psi_list[0]
    for psi in psi_list[1:]:
        total_psi = np.kron(total_psi, psi)
    return total_psi


def eternal_attractor_converge(psi: np.ndarray) -> np.ndarray:
    """
    永恒吸引子收敛：全域L2归一化，熵减锚定基准基矢
    消除演化发散，强制态矢量模长归一，实现稳态收敛
    """
    norm = np.linalg.norm(psi)
    if norm < 1e-12:
        raise ValueError("态矢量模趋近于0，空间坍缩")
    psi_normed = psi / norm
    return psi_normed

def multi_step_evolve(dp: DragonParticleUnitary, psi_init: np.ndarray, steps: int):
    psi = psi_init.copy()
    for _ in range(steps):
        U = dp.generate_unitary()
        psi = dp.evolve_state(psi, U)
        psi = eternal_attractor_converge(psi)
    return psi

def phase_shift_unitary(U: np.ndarray, theta: float) -> np.ndarray:
    """给龙粒子酉算子附加全局相位，微调演化趋势"""
    phase = np.exp(1j * theta)
    return phase * U
