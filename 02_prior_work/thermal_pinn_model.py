import torch
import torch.nn as nn


class ThermalDeformationPINN(nn.Module):
    """
    열전도에 의한 3D 물체 변형 예측 PINN 모델

    물리 방정식:
        1. 정상상태 열전도 방정식: k * ∇²T = 0
        2. 열응력-평형 방정식: ∇·σ = 0
           σᵢⱼ = λδᵢⱼ(εₖₖ - 3α∆T) + 2μ(εᵢⱼ - α∆Tδᵢⱼ)

    입력: (x, y, z) 또는 (x, y, z, t) — 3D/시간 좌표
    출력: (T, u, v, w) — 온도 + 3D 변위
    """

    def __init__(
        self,
        hidden_dim=256,
        num_layers=10,
        input_dim=3,
        separate_branches=False,
        shared_layers=5,
        temp_layers=4,
        disp_layers=3,
        temp_hidden_dim=None,
        disp_hidden_dim=None,
        hard_bc_temp=False,
        temp_bc_hot=100.0,
        temp_bc_cold=20.0,
        bc_x_min=0.0,
        bc_x_max=1.0,
    ):
        super().__init__()

        if input_dim not in (3, 4):
            raise ValueError(f"input_dim must be 3 or 4, got {input_dim}")
        self.input_dim = input_dim
        self.separate_branches = separate_branches
        self.hard_bc_temp = hard_bc_temp
        self.temp_bc_hot = float(temp_bc_hot)
        self.temp_bc_cold = float(temp_bc_cold)
        self.bc_x_min = float(bc_x_min)
        self.bc_x_max = float(bc_x_max)

        if temp_hidden_dim is None:
            temp_hidden_dim = hidden_dim
        if disp_hidden_dim is None:
            disp_hidden_dim = hidden_dim

        if not separate_branches:
            # ── 기존 공유 트렁크 네트워크 (레거시 호환) ──
            trunk_layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
            for _ in range(num_layers - 2):
                trunk_layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
            self.trunk = nn.Sequential(*trunk_layers)

            # ── 출력 헤드 ──
            self.head_T = nn.Linear(hidden_dim, 1)   # 온도
            self.head_u = nn.Linear(hidden_dim, 3)   # 변위 (u, v, w)
        else:
            # ── 분리 브랜치 구조: shared trunk + temp branch + disp branch ──
            self.trunk = self._build_feature_mlp(input_dim, hidden_dim, shared_layers)
            self.temp_branch = self._build_feature_mlp(hidden_dim, temp_hidden_dim, temp_layers)
            self.disp_branch = self._build_feature_mlp(hidden_dim, disp_hidden_dim, disp_layers)
            self.head_T = nn.Linear(temp_hidden_dim, 1)
            self.head_u = nn.Linear(disp_hidden_dim, 3)

        # ── 학습 가능한 물리 상수 ──
        # 실제 값은 sigmoid/softplus 변환 후 사용
        # Phase 2: 초기값을 이론값 방향으로 설정 (Option A)
        self.raw_E = nn.Parameter(torch.tensor([0.2]))       # Young's modulus (→ ~1.1e11 Pa)
        self.raw_nu = nn.Parameter(torch.tensor([0.0]))      # Poisson's ratio
        self.raw_alpha = nn.Parameter(torch.tensor([0.12]))   # 열팽창 계수 (→ ~6.4e-6 /K)
        self.raw_k = nn.Parameter(torch.tensor([0.0]))        # 열전도도

        # 스케일링 상수 (대표값 기준 — 강철)
        self.E_scale = 2e11       # ~200 GPa
        self.alpha_scale = 1.2e-5 # ~12 μm/(m·°C)
        self.k_scale = 50.0       # ~50 W/(m·K)
        self.T_ref = 20.0         # 기준 온도 (°C)

        # 정규화 상수 (특성 응력 σ₀ = E·α·ΔT)
        self.sigma_ref = self.E_scale * 0.5 * self.alpha_scale * 80.0  # ~9.6e4

    # ─────────────────── 물리 파라미터 접근자 ───────────────────

    def get_E(self):
        return self.E_scale * torch.sigmoid(self.raw_E)

    def get_nu(self):
        return 0.49 * torch.sigmoid(self.raw_nu)  # (0, 0.49)

    def get_alpha(self):
        return self.alpha_scale * torch.sigmoid(self.raw_alpha)

    def get_k(self):
        return self.k_scale * torch.sigmoid(self.raw_k)

    def get_lame(self):
        E = self.get_E()
        nu = self.get_nu()
        mu = E / (2.0 * (1.0 + nu))
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return lam, mu

    # ─────────────────── Forward ───────────────────

    @staticmethod
    def _build_feature_mlp(in_dim, hidden_dim, n_layers):
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        return nn.Sequential(*layers)

    def forward(self, coords):
        """
        Args:
            coords: (N, 3) 또는 (N, 4) 텐서  — requires_grad 필요
        Returns:
            T:   (N, 1) 온도
            uvw: (N, 3) 변위
        """
        h = self.trunk(coords)
        if self.separate_branches:
            h_t = self.temp_branch(h)
            h_u = self.disp_branch(h)
            T_raw = self.head_T(h_t)  # (N, 1)
            uvw = self.head_u(h_u)    # (N, 3)
        else:
            T_raw = self.head_T(h)    # (N, 1)
            uvw = self.head_u(h)      # (N, 3)

        if self.hard_bc_temp:
            # Hard temperature BC on x=x_min/x_max: T = T_base + xi*(1-xi)*N(x)
            # This keeps boundary values fixed while allowing interior flexibility.
            x = coords[:, 0:1]
            denom = (self.bc_x_max - self.bc_x_min) + 1e-12
            xi = torch.clamp((x - self.bc_x_min) / denom, 0.0, 1.0)
            T_base = self.temp_bc_hot * (1.0 - xi) + self.temp_bc_cold * xi
            T = T_base + xi * (1.0 - xi) * T_raw
        else:
            T = T_raw
        return T, uvw

    # ─────────────────── 1차 미분 유틸 ───────────────────

    @staticmethod
    def _grad(y, x, create_graph=True):
        """스칼라/벡터 y의 x에 대한 그래디언트 (열 단위)"""
        return torch.autograd.grad(
            y, x, grad_outputs=torch.ones_like(y),
            create_graph=create_graph, retain_graph=True
        )[0]

    # ─────────────────── 물리 잔차 ───────────────────

    def heat_equation_residual(self, T, coords):
        """
        정상상태 열전도 잔차: k * (∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²) = 0
        Returns: scalar mean residual²
        """
        dT = self._grad(T, coords)                    # (N, 3)
        laplacian = torch.zeros_like(T)                # (N, 1)
        for i in range(3):
            dTi = dT[:, i:i+1]                         # (N, 1)
            d2Ti = self._grad(dTi, coords)[:, i:i+1]   # (N, 1)
            laplacian = laplacian + d2Ti

        k = self.get_k()
        residual = k * laplacian                       # should → 0
        return torch.mean(residual ** 2)

    def transient_heat_equation_residual(self, T, coords, rho_cp=1.0):
        """
        비정상 열전도 잔차: rho_cp * ∂T/∂t - k * ∇²T = 0
        coords는 (N, 4) = (x, y, z, t)
        Returns: scalar mean residual²
        """
        if coords.shape[1] < 4:
            raise ValueError("transient residual requires coords with time dimension (N, 4)")

        dT = self._grad(T, coords)                     # (N, 4)
        dT_dt = dT[:, 3:4]                             # (N, 1)

        laplacian = torch.zeros_like(T)
        for i in range(3):
            dTi = dT[:, i:i+1]
            d2Ti = self._grad(dTi, coords)[:, i:i+1]
            laplacian = laplacian + d2Ti

        k = self.get_k()
        residual = rho_cp * dT_dt - k * laplacian
        return torch.mean(residual ** 2)

    def equilibrium_residual(self, T, uvw, coords):
        """
        열응력 평형 잔차: ∂σᵢⱼ/∂xⱼ = 0
        σᵢⱼ = λδᵢⱼ(εₖₖ − 3α∆T) + 2μ(εᵢⱼ − α∆T δᵢⱼ)
        Returns: scalar mean residual²
        """
        lam, mu = self.get_lame()
        alpha = self.get_alpha()
        dT = T - self.T_ref                           # (N, 1)

        # 변위 그래디언트 ∂uᵢ/∂xⱼ (공간축만 사용)  →  (N, 3, 3)
        du = []
        for i in range(3):
            du_i = self._grad(uvw[:, i:i+1], coords)[:, :3]  # (N, 3)
            du.append(du_i)
        du = torch.stack(du, dim=1)                        # (N, 3, 3)

        # 변형률 텐서 ε = 0.5*(∇u + ∇uᵀ)
        strain = 0.5 * (du + du.transpose(1, 2))           # (N, 3, 3)
        trace_strain = strain[:, 0, 0] + strain[:, 1, 1] + strain[:, 2, 2]  # (N,)

        # 응력 텐서 σ = λ(tr(ε)−3α∆T)I + 2μ(ε − α∆T·I)
        eye = torch.eye(3, device=coords.device).unsqueeze(0)  # (1,3,3)
        dT_expand = dT.squeeze(-1).unsqueeze(-1).unsqueeze(-1)  # (N,1,1)
        sigma = (
            lam * (trace_strain.unsqueeze(-1).unsqueeze(-1) - 3.0 * alpha * dT_expand) * eye
            + 2.0 * mu * (strain - alpha * dT_expand * eye)
        )  # (N, 3, 3)

        # 평형: ∂σᵢⱼ/∂xⱼ = 0  →  각 i에 대해 div(σ_i)
        div_sigma = torch.zeros(coords.shape[0], 3, device=coords.device)
        for i in range(3):
            for j in range(3):
                sij = sigma[:, i, j]                                # (N,)
                dsij = self._grad(sij.unsqueeze(-1), coords)       # (N, 3)
                div_sigma[:, i] = div_sigma[:, i] + dsij[:, j]

        # 특성 응력으로 정규화하여 스케일 안정화
        div_sigma_norm = div_sigma / (self.sigma_ref + 1e-12)
        return torch.mean(div_sigma_norm ** 2)

    # ─────────────────── 경계 조건 손실 ───────────────────

    @staticmethod
    def boundary_loss(pred, target):
        """경계 조건 MSE 손실"""
        return torch.mean((pred - target) ** 2)

    # ─────────────────── 점별 열잔차 (Importance Sampling용) ───────────────────

    def heat_equation_residual_per_point(self, T, coords):
        """
        정상상태 열전도 방정식 잔차 (점별)
        Returns: (N,) 각 점의 제곱 잔차
        """
        dT = self._grad(T, coords)                    # (N, 3)
        laplacian = torch.zeros_like(T)                # (N, 1)
        for i in range(3):
            dTi = dT[:, i:i+1]                         # (N, 1)
            d2Ti = self._grad(dTi, coords)[:, i:i+1]   # (N, 1)
            laplacian = laplacian + d2Ti

        k = self.get_k()
        residual = k * laplacian                       # (N, 1)
        return (residual ** 2).squeeze(-1)             # (N,)
