
# 모델 테스트 스크립트 (conda 환경에서 실행)
import torch
import torch.nn as nn
import numpy as np

class ElasticityPINN(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=256, num_layers=8):
        super(ElasticityPINN, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(nn.Linear(hidden_dim, input_dim))
        self.activation = nn.Tanh()
        self.E = nn.Parameter(torch.tensor([1000.0], requires_grad=True))
        self.nu = nn.Parameter(torch.tensor([0.3], requires_grad=True))
    
    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)

# 체크포인트 로드 및 테스트
try:
    model = ElasticityPINN()
    checkpoint = torch.load('checkpoints/pinn_model_checkpoint_epoch_16.pt', map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("✅ 모델 로드 성공!")
    print(f"📊 학습된 탄성 계수 E: {model.E.item():.2f}")
    print(f"📊 학습된 포아송 비 nu: {model.nu.item():.3f}")
    
    # 테스트 예측
    with torch.no_grad():
        test_input = torch.tensor([[0.5, 0.5, 1.0]], dtype=torch.float32)  # x, y, t
        prediction = model(test_input)
        print(f"🎯 중심점 예측: ux={prediction[0,0]:.6f}, uy={prediction[0,1]:.6f}, uz={prediction[0,2]:.6f}")
        
        # 시간에 따른 변화
        time_points = torch.linspace(0, 2, 11).unsqueeze(1)
        xy_center = torch.tensor([0.5, 0.5]).unsqueeze(0).repeat(11, 1)
        inputs = torch.cat([xy_center, time_points], dim=1)
        predictions = model(inputs)
        
        print("⏰ 시간별 uz 변화:")
        for i, (t, uz) in enumerate(zip(time_points.flatten(), predictions[:, 2])):
            print(f"  t={t:.1f}: uz={uz:.6f}")
    
except Exception as e:
    print(f"❌ 테스트 실패: {e}")
