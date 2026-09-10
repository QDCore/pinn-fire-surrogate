"""
실제 시뮬레이션/실험 데이터 로더

지원 포맷:
    - CSV: (x, y, z, T, ux, uy, uz) 컬럼
    - NumPy: .npy / .npz
    - PyTorch: .pt
    - VTK: .vtu / .vtk (선택적, pyvista 필요)

사용 예시:
    loader = ThermalDataLoader("data.csv", val_ratio=0.2)
    train_data, val_data = loader.get_splits()
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


class ThermalDataset(Dataset):
    """열변형 데이터셋"""

    def __init__(self, coords, T, uvw):
        """
        Args:
            coords: (N, 3) 좌표
            T:      (N, 1) 온도
            uvw:    (N, 3) 변위
        """
        self.coords = torch.as_tensor(coords, dtype=torch.float32)
        self.T = torch.as_tensor(T, dtype=torch.float32)
        self.uvw = torch.as_tensor(uvw, dtype=torch.float32)

        if self.T.dim() == 1:
            self.T = self.T.unsqueeze(-1)

    def __len__(self):
        return self.coords.shape[0]

    def __getitem__(self, idx):
        return self.coords[idx], self.T[idx], self.uvw[idx]


class ThermalDataLoader:
    """
    다양한 포맷의 열변형 데이터를 로드하고 전처리하는 유틸리티

    컬럼 매핑 (CSV):
        x, y, z        → 좌표
        T (또는 temperature) → 온도
        ux, uy, uz (또는 u, v, w 또는 disp_x, disp_y, disp_z) → 변위
    """

    # CSV 컬럼명 별칭 매핑
    COORD_ALIASES = {
        "x": 0, "X": 0, "coord_x": 0,
        "y": 1, "Y": 1, "coord_y": 1,
        "z": 2, "Z": 2, "coord_z": 2,
    }
    TEMP_ALIASES = {"T", "temperature", "Temperature", "temp", "TEMP"}
    DISP_ALIASES = [
        {"ux", "u", "disp_x", "UX", "U", "displacement_x"},
        {"uy", "v", "disp_y", "UY", "V", "displacement_y"},
        {"uz", "w", "disp_z", "UZ", "W", "displacement_z"},
    ]

    def __init__(self, file_path, val_ratio=0.2, seed=42, normalize=True):
        """
        Args:
            file_path: 데이터 파일 경로
            val_ratio: 검증 데이터 비율 (0~1)
            seed:      랜덤 시드
            normalize: 입출력 정규화 여부
        """
        self.file_path = file_path
        self.val_ratio = val_ratio
        self.seed = seed
        self.normalize = normalize

        # 데이터 로드
        self.coords, self.T, self.uvw = self._load(file_path)
        print(f"데이터 로드 완료: {len(self.coords)} 포인트 ({file_path})")

        # 정규화 통계 저장
        self.stats = {}
        if normalize:
            self._compute_and_apply_normalization()

        # 학습/검증 분할
        self._split(val_ratio, seed)

    # ─────────────────── 로드 ───────────────────

    def _load(self, path):
        ext = os.path.splitext(path)[1].lower()

        if ext == ".csv":
            return self._load_csv(path)
        elif ext == ".npy":
            return self._load_npy(path)
        elif ext in (".npz",):
            return self._load_npz(path)
        elif ext == ".pt":
            return self._load_pt(path)
        elif ext in (".vtu", ".vtk"):
            return self._load_vtk(path)
        else:
            raise ValueError(f"지원하지 않는 파일 포맷: {ext}")

    def _load_csv(self, path):
        """CSV 파일 로드 — 자동 컬럼 매핑"""
        import csv as csv_mod

        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv_mod.reader(f)
            header = next(reader)
        header = [h.strip() for h in header]

        # 컬럼 인덱스 찾기
        coord_cols = self._find_columns(header, "coords")
        temp_col = self._find_columns(header, "temperature")
        disp_cols = self._find_columns(header, "displacement")

        data = np.loadtxt(path, delimiter=",", skiprows=1)
        coords = data[:, coord_cols].astype(np.float32)
        T = data[:, temp_col].astype(np.float32).reshape(-1, 1)
        uvw = data[:, disp_cols].astype(np.float32)

        return coords, T, uvw

    def _find_columns(self, header, field_type):
        """헤더에서 컬럼 인덱스 자동 탐색"""
        if field_type == "coords":
            indices = []
            for axis in range(3):
                for alias, ax_id in self.COORD_ALIASES.items():
                    if ax_id == axis and alias in header:
                        indices.append(header.index(alias))
                        break
                else:
                    indices.append(axis)  # fallback: 처음 3개 컬럼
            return indices

        elif field_type == "temperature":
            for alias in self.TEMP_ALIASES:
                if alias in header:
                    return [header.index(alias)]
            return [3]  # fallback: 4번째 컬럼

        elif field_type == "displacement":
            indices = []
            for axis_set in self.DISP_ALIASES:
                found = False
                for alias in axis_set:
                    if alias in header:
                        indices.append(header.index(alias))
                        found = True
                        break
                if not found:
                    indices.append(4 + len(indices))  # fallback
            return indices

    def _load_npy(self, path):
        """NumPy .npy 파일 (N, 7) 형태"""
        data = np.load(path).astype(np.float32)
        return data[:, :3], data[:, 3:4], data[:, 4:7]

    def _load_npz(self, path):
        """NumPy .npz 파일"""
        data = np.load(path)
        coords = data.get("coords", data.get("xyz", None))
        T = data.get("T", data.get("temperature", None))
        uvw = data.get("uvw", data.get("displacement", None))

        if coords is None or T is None or uvw is None:
            keys = list(data.keys())
            raise ValueError(
                f"npz 파일에 필요한 키를 찾을 수 없습니다. "
                f"사용 가능한 키: {keys}. "
                f"필요한 키: coords/xyz, T/temperature, uvw/displacement"
            )
        T = T.reshape(-1, 1) if T.ndim == 1 else T
        return coords.astype(np.float32), T.astype(np.float32), uvw.astype(np.float32)

    def _load_pt(self, path):
        """PyTorch .pt 파일"""
        data = torch.load(path, weights_only=True)
        coords = data["coords"].numpy()
        T = data["T"].numpy().reshape(-1, 1)
        uvw = data["uvw"].numpy()
        return coords.astype(np.float32), T.astype(np.float32), uvw.astype(np.float32)

    def _load_vtk(self, path):
        """VTK/VTU 파일 (pyvista 필요)"""
        try:
            import pyvista as pv
        except ImportError:
            raise ImportError(
                "VTK 파일을 읽으려면 pyvista가 필요합니다: pip install pyvista"
            )
        mesh = pv.read(path)
        coords = np.array(mesh.points, dtype=np.float32)

        # 온도 찾기
        T = None
        for name in ["T", "temperature", "Temperature", "TEMP"]:
            if name in mesh.point_data:
                T = np.array(mesh.point_data[name], dtype=np.float32).reshape(-1, 1)
                break
        if T is None:
            raise ValueError(f"VTK 파일에서 온도 데이터를 찾을 수 없습니다. "
                             f"사용 가능한 필드: {list(mesh.point_data.keys())}")

        # 변위 찾기
        uvw = None
        for name in ["displacement", "U", "uvw", "disp"]:
            if name in mesh.point_data:
                uvw = np.array(mesh.point_data[name], dtype=np.float32)
                break
        if uvw is None:
            # 개별 컴포넌트 시도
            ux = uy = uz = None
            for ax, aliases in enumerate([
                {"ux", "UX", "disp_x"}, {"uy", "UY", "disp_y"}, {"uz", "UZ", "disp_z"}
            ]):
                for alias in aliases:
                    if alias in mesh.point_data:
                        val = np.array(mesh.point_data[alias], dtype=np.float32)
                        if ax == 0: ux = val
                        elif ax == 1: uy = val
                        else: uz = val
                        break
            if ux is not None and uy is not None and uz is not None:
                uvw = np.stack([ux, uy, uz], axis=-1)
            else:
                raise ValueError(f"VTK 파일에서 변위 데이터를 찾을 수 없습니다. "
                                 f"사용 가능한 필드: {list(mesh.point_data.keys())}")

        return coords, T, uvw

    # ─────────────────── 정규화 ───────────────────

    def _compute_and_apply_normalization(self):
        """Min-Max 정규화 통계 계산 및 적용"""
        self.stats["coords_min"] = self.coords.min(axis=0)
        self.stats["coords_max"] = self.coords.max(axis=0)
        self.stats["T_min"] = self.T.min()
        self.stats["T_max"] = self.T.max()
        self.stats["uvw_mean"] = self.uvw.mean(axis=0)
        self.stats["uvw_std"] = self.uvw.std(axis=0) + 1e-12

        # 좌표: [0, 1] 범위로
        coord_range = self.stats["coords_max"] - self.stats["coords_min"] + 1e-12
        self.coords_norm = (self.coords - self.stats["coords_min"]) / coord_range

        # 온도: [0, 1]
        T_range = self.stats["T_max"] - self.stats["T_min"] + 1e-12
        self.T_norm = (self.T - self.stats["T_min"]) / T_range

        # 변위: z-score
        self.uvw_norm = (self.uvw - self.stats["uvw_mean"]) / self.stats["uvw_std"]

        print(f"  좌표 범위: {self.stats['coords_min']} ~ {self.stats['coords_max']}")
        print(f"  온도 범위: {self.stats['T_min']:.2f} ~ {self.stats['T_max']:.2f}")
        print(f"  변위 std:  {self.stats['uvw_std']}")

    def denormalize_T(self, T_norm):
        """정규화된 온도를 원래 스케일로 복원"""
        T_range = self.stats["T_max"] - self.stats["T_min"] + 1e-12
        if isinstance(T_norm, torch.Tensor):
            return T_norm * T_range + self.stats["T_min"]
        return T_norm * T_range + self.stats["T_min"]

    def normalize_coords(self, coords):
        """좌표를 [0, 1] 정규화 스케일로 변환"""
        if not self.normalize:
            return coords

        coord_min = self.stats["coords_min"]
        coord_max = self.stats["coords_max"]
        coord_range = coord_max - coord_min + 1e-12

        if isinstance(coords, torch.Tensor):
            min_t = torch.as_tensor(coord_min, device=coords.device, dtype=coords.dtype)
            range_t = torch.as_tensor(coord_range, device=coords.device, dtype=coords.dtype)
            return (coords - min_t) / range_t

        return (coords - coord_min) / coord_range

    def denormalize_coords(self, coords_norm):
        """정규화 좌표를 원래 좌표 스케일로 복원"""
        if not self.normalize:
            return coords_norm

        coord_min = self.stats["coords_min"]
        coord_max = self.stats["coords_max"]
        coord_range = coord_max - coord_min + 1e-12

        if isinstance(coords_norm, torch.Tensor):
            min_t = torch.as_tensor(coord_min, device=coords_norm.device, dtype=coords_norm.dtype)
            range_t = torch.as_tensor(coord_range, device=coords_norm.device, dtype=coords_norm.dtype)
            return coords_norm * range_t + min_t

        return coords_norm * coord_range + coord_min

    def denormalize_uvw(self, uvw_norm):
        """정규화된 변위를 원래 스케일로 복원"""
        if isinstance(uvw_norm, torch.Tensor):
            mean = torch.tensor(self.stats["uvw_mean"], device=uvw_norm.device)
            std = torch.tensor(self.stats["uvw_std"], device=uvw_norm.device)
            return uvw_norm * std + mean
        return uvw_norm * self.stats["uvw_std"] + self.stats["uvw_mean"]

    # ─────────────────── 분할 ───────────────────

    def _split(self, val_ratio, seed):
        """학습/검증 데이터 분할"""
        n = len(self.coords)
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n)

        n_val = int(n * val_ratio)
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
        self.train_idx = train_idx
        self.val_idx = val_idx

        if self.normalize:
            c, t, u = self.coords_norm, self.T_norm, self.uvw_norm
        else:
            c, t, u = self.coords, self.T, self.uvw

        self.train_dataset = ThermalDataset(c[train_idx], t[train_idx], u[train_idx])
        self.val_dataset = ThermalDataset(c[val_idx], t[val_idx], u[val_idx])

        print(f"  학습: {len(self.train_dataset)}, 검증: {len(self.val_dataset)}")

    def get_splits(self):
        """학습/검증 Dataset 반환"""
        return self.train_dataset, self.val_dataset

    def _build_case2_boundary_weights(
        self,
        boundary_band_ratio=0.12,
        boundary_sample_boost=3.0,
        boundary_mode="both",
    ):
        """중공 원통(case2) 경계층 oversampling용 학습 샘플 가중치 생성."""
        if len(self.train_dataset) == 0:
            return np.array([], dtype=np.float64)

        # 기하학 판단/반경 계산은 실제 좌표 기준으로 수행.
        coords_train = self.coords[self.train_idx]
        y = coords_train[:, 1]
        z = coords_train[:, 2]

        cy = 0.5 * (y.min() + y.max())
        cz = 0.5 * (z.min() + z.max())
        r = np.sqrt((y - cy) ** 2 + (z - cz) ** 2)

        r_min = float(r.min())
        r_max = float(r.max())
        r_span = r_max - r_min

        weights = np.ones(len(coords_train), dtype=np.float64)
        if r_span <= 1e-12:
            return weights

        band = max(1e-12, boundary_band_ratio * r_span)
        inner_mask = r <= (r_min + band)
        outer_mask = r >= (r_max - band)

        if boundary_mode in ("both", "inner"):
            weights[inner_mask] *= max(boundary_sample_boost, 1.0)
        if boundary_mode in ("both", "outer"):
            weights[outer_mask] *= max(boundary_sample_boost, 1.0)

        print(
            "  boundary oversampling: "
            f"mode={boundary_mode}, band={boundary_band_ratio:.3f}, boost={boundary_sample_boost:.2f}, "
            f"inner={int(inner_mask.sum())}, outer={int(outer_mask.sum())}"
        )
        return weights

    def get_dataloaders(
        self,
        batch_size=1024,
        num_workers=0,
        case2_boundary_oversample=False,
        boundary_band_ratio=0.12,
        boundary_sample_boost=3.0,
        boundary_mode="both",
    ):
        """학습/검증 DataLoader 반환"""
        sampler = None
        shuffle = True
        if case2_boundary_oversample:
            weights = self._build_case2_boundary_weights(
                boundary_band_ratio=boundary_band_ratio,
                boundary_sample_boost=boundary_sample_boost,
                boundary_mode=boundary_mode,
            )
            if len(weights) > 0:
                sampler = WeightedRandomSampler(
                    weights=torch.as_tensor(weights, dtype=torch.double),
                    num_samples=len(weights),
                    replacement=True,
                )
                shuffle = False

        train_loader = DataLoader(
            self.train_dataset, batch_size=batch_size,
            shuffle=shuffle, sampler=sampler, num_workers=num_workers, pin_memory=True
        )
        val_loader = DataLoader(
            self.val_dataset, batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=True
        )
        return train_loader, val_loader

    def save_stats(self, path):
        """정규화 통계 저장 (추론 시 필요)"""
        torch.save(self.stats, path)
        print(f"정규화 통계 저장: {path}")

    @staticmethod
    def load_stats(path):
        """정규화 통계 로드"""
        return torch.load(path, weights_only=True)
