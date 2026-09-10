"""Dataset implementation for mesh graphs."""
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Any
import enum
import tensorflow as tf

class NodeType(enum.IntEnum):
    NORMAL = 0
    OBSTACLE = 1
    AIRFOIL = 2
    HANDLE = 3
    INFLOW = 4
    OUTFLOW = 5
    WALL_BOUNDARY = 6
    SIZE = 9

def _parse_feature(feature: tf.Tensor, dtype: str) -> np.ndarray:
    """Parse TensorFlow feature into numpy arrays."""
    if dtype == 'float32':
        return np.frombuffer(feature.numpy(), dtype=np.float32)
    elif dtype == 'int32':
        return np.frombuffer(feature.numpy(), dtype=np.int32)
    elif dtype == 'int64':
        return np.frombuffer(feature.numpy(), dtype=np.int64)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

class MeshGraphDataset(Dataset):
    """Dataset for mesh graph data."""
    
    def __init__(self, path: str, split: str, fields: List[str] = None,
                 add_history: bool = False, noise_field: str = None,
                 noise_scale: float = 0.0, noise_gamma: float = 0.0):
        """Initialize dataset.
        
        Args:
            path: Path to dataset directory
            split: Which split to load ('train', 'test', 'valid')
            fields: List of fields to include in targets
            add_history: Whether to include previous timestep data
            noise_field: Field to add noise to during training
            noise_scale: Scale of noise to add
            noise_gamma: Noise propagation factor
        """
        self.path = path
        self.split = split
        self.fields = fields or []
        self.add_history = add_history
        self.noise_field = noise_field
        self.noise_scale = noise_scale
        self.noise_gamma = noise_gamma
        
        # Load metadata
        with open(os.path.join(path, 'meta.json'), 'r') as f:
            self.meta = json.load(f)
            
        # Load data
        self.trajectories = self._load_data()
        
    def _load_data(self) -> List[Dict[str, torch.Tensor]]:
        """Load the raw data."""
        print(f"Loading {self.split} data from {self.path}...")
        trajectories = []
        num_records = 0
        
        # Define feature description for parsing
        feature_description = {}
        for key, field in self.meta['features'].items():
            feature_description[key] = tf.io.FixedLenFeature([], tf.string)
            if field['type'] == 'dynamic_varlen':
                feature_description[f'length_{key}'] = tf.io.FixedLenFeature([], tf.int64)
                
        # Create TFRecordDataset
        dataset = tf.data.TFRecordDataset(os.path.join(self.path, f"{self.split}.tfrecord"))
        
        for raw_record in dataset:
            num_records += 1
            if num_records % 100 == 0:
                print(f"Processing record {num_records}...")
            
            # Parse the record
            example = tf.io.parse_single_example(raw_record, feature_description)
            trajectory = {}
            
            for key, field in self.meta['features'].items():
                # Parse the feature
                data = _parse_feature(example[key], field['dtype'])
                
                # Handle dynamic length features
                if field['type'] == 'dynamic_varlen':
                    length = int(example[f'length_{key}'].numpy())
                    data = data[:length * np.prod(field['shape'][1:])]
                
                # Reshape according to metadata
                try:
                    data = data.reshape(field['shape'])
                    trajectory[key] = torch.from_numpy(data.astype(np.float32))
                except Exception as e:
                    print(f"Error reshaping {key}: {e}")
                    continue
            
            if all(k in trajectory for k in self.meta['features'].keys()):
                trajectories.append(trajectory)
        
        print(f"Processed {len(trajectories)} complete trajectories from {num_records} records")
        return trajectories
        
    def __len__(self) -> int:
        return len(self.trajectories)
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single trajectory."""
        trajectory = self.trajectories[idx]
        out = {}
        
        # Add main fields
        for key, val in trajectory.items():
            out[key] = val
            
        # Add target fields
        if self.fields:
            for key in self.fields:
                if self.add_history:
                    out[f'prev|{key}'] = trajectory[key][:-2]
                out[f'target|{key}'] = trajectory[key][2:]
                out[key] = trajectory[key][1:-1]
                
        # Add noise if requested
        if self.noise_field and self.noise_scale > 0:
            noise = torch.randn_like(out[self.noise_field]) * self.noise_scale
            mask = (out['node_type'] == NodeType.NORMAL).float()
            noise = noise * mask
            out[self.noise_field] = out[self.noise_field] + noise
            out[f'target|{self.noise_field}'] = (
                out[f'target|{self.noise_field}'] + 
                (1.0 - self.noise_gamma) * noise
            )
            
        return out

def collate_tensors(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Collate a list of dictionaries of tensors into a dictionary of batched tensors with padding."""
    # Find maximum dimensions for each field
    max_dims = {}
    for k in batch[0].keys():
        dims = [b[k].shape for b in batch]
        # Ensure all dimensions are at least 1
        max_dims[k] = [max(max(d[i] for d in dims), 1) for i in range(len(dims[0]))]
    
    # Pad and stack tensors
    batched = {}
    for k in batch[0].keys():
        padded_list = []
        for b in batch:
            tensor = b[k]
            if tensor.numel() == 0:  # Handle empty tensors
                # Create a zero tensor with minimum dimensions
                tensor = torch.zeros(max_dims[k], dtype=tensor.dtype, device=tensor.device)
            else:
                pad_size = []
                for i, (current, maximum) in enumerate(zip(tensor.shape, max_dims[k])):
                    pad_size.extend([0, maximum - current])  # Padding at the end of each dimension
                if pad_size:  # Only pad if necessary
                    pad_size.reverse()  # torch.pad expects sizes in reverse order
                    tensor = torch.nn.functional.pad(tensor, pad_size)
            padded_list.append(tensor)
        batched[k] = torch.stack(padded_list)
    return batched

def get_dataloader(path: str, split: str, batch_size: int = 1,
                  fields: List[str] = None, add_history: bool = False,
                  noise_field: str = None, noise_scale: float = 0.0,
                  noise_gamma: float = 0.0, shuffle: bool = True,
                  num_workers: int = 0) -> DataLoader:
    """Create a dataloader for the mesh graph dataset."""
    dataset = MeshGraphDataset(
        path=path,
        split=split,
        fields=fields,
        add_history=add_history,
        noise_field=noise_field,
        noise_scale=noise_scale,
        noise_gamma=noise_gamma
    )
    
    if len(dataset) == 0:
        raise ValueError(f"No valid trajectories found in {path}/{split}.tfrecord")
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_tensors
    )