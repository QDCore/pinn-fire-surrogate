import torch
import torch.nn as nn

class ElasticityPINN(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=128, num_layers=8):
        super(ElasticityPINN, self).__init__()
        
        # 신경망 레이어 구성
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        
        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            
        self.layers.append(nn.Linear(hidden_dim, input_dim))
        
        # 활성화 함수
        self.activation = nn.Tanh()
        
        # 물리 상수 (학습 가능한 파라미터로 설정)
        self.E = nn.Parameter(torch.tensor([1000.0], requires_grad=True))  # Young's modulus
        self.nu = nn.Parameter(torch.tensor([0.3], requires_grad=True))    # Poisson's ratio
        
        # 파라미터 범위 제한을 위한 변환 함수 추가
        self.E_scale = 1e4  # Young's modulus 스케일링 팩터
        self.nu_min = 0.0   # Poisson's ratio 최소값
        self.nu_max = 0.5   # Poisson's ratio 최대값
        
    def forward(self, x):
        """
        입력:
            x: (batch_size, num_points, 3) 형태의 텐서
        출력:
            displacement: (batch_size, num_points, 3) 형태의 변위 예측
        """
        for i, layer in enumerate(self.layers[:-1]):
            x = self.activation(layer(x))
        return self.layers[-1](x)
    
    def compute_gradient(self, displacement, coords):
        """변위 그래디언트 계산"""
        batch_size = coords.shape[0] if len(coords.shape) > 2 else 1
        num_points = coords.shape[-2]
        
        if len(coords.shape) == 2:  # [num_points, 3]
            coords = coords.unsqueeze(0)  # [1, num_points, 3]
            displacement = displacement.unsqueeze(0)  # [1, num_points, 3]
            
        grad_components = []
        
        for i in range(3):  # x, y, z 방향
            grad_i = torch.autograd.grad(
                displacement[..., i].sum(),
                coords,
                create_graph=True
            )[0]  # [batch_size, num_points, 3]
            grad_components.append(grad_i)
            
        # [batch_size, num_points, 3, 3] 형태로 변환
        grad = torch.stack(grad_components, dim=-2)
        
        if batch_size == 1:
            grad = grad.squeeze(0)  # [num_points, 3, 3]
            
        return grad
    
    def elastic_strain_energy(self, displacement, coords):
        """탄성 변형 에너지 계산"""
        # 배치 크기 확인
        batch_size = coords.shape[0] if len(coords.shape) > 2 else 1
        
        # 변형률 텐서 계산 [batch_size, num_points, 3, 3] 또는 [num_points, 3, 3]
        grad_u = self.compute_gradient(displacement, coords)
        
        # 응력 텐서 계산 (Hooke's law)
        strain = 0.5 * (grad_u + grad_u.transpose(-2, -1))
        trace_strain = torch.diagonal(strain, dim1=-2, dim2=-1).sum(-1)
        
        # 물리 파라미터 범위 제한
        E_scaled = self.E_scale * torch.sigmoid(self.E)  # Young's modulus를 양수로 제한
        nu_scaled = self.nu_min + (self.nu_max - self.nu_min) * torch.sigmoid(self.nu)  # Poisson's ratio를 [0, 0.5] 범위로 제한
        
        # Lamé parameters
        mu = E_scaled / (2 * (1 + nu_scaled))
        lambda_ = E_scaled * nu_scaled / ((1 + nu_scaled) * (1 - 2 * nu_scaled))
        
        # 변형 에너지 밀도 계산
        energy_density = mu * torch.sum(strain * strain, dim=(-2, -1)) + \
                        0.5 * lambda_ * trace_strain * trace_strain
        
        return torch.mean(energy_density)
    
    def momentum_residual(self, displacement, coords):
        """운동량 보존 잔차 계산"""
        batch_size = coords.shape[0] if len(coords.shape) > 2 else 1
        num_points = coords.shape[-2]
        
        if len(coords.shape) == 2:
            coords = coords.unsqueeze(0)
            displacement = displacement.unsqueeze(0)
            
        grad_u = self.compute_gradient(displacement, coords)  # [batch_size, num_points, 3, 3]
        
        # 응력 텐서의 발산 계산
        div_sigma = torch.zeros(batch_size, num_points, 3, device=coords.device)
        
        for i in range(3):
            div_i = torch.autograd.grad(
                grad_u[..., i, :].sum(),
                coords,
                create_graph=True
            )[0]  # [batch_size, num_points, 3]
            div_sigma[..., i] = div_i.sum(-1)  # Sum over the spatial dimensions
        
        # Compute the norm of divergence for each point in the batch
        residual = torch.norm(div_sigma, dim=-1)  # [batch_size, num_points]
        
        return torch.mean(residual)