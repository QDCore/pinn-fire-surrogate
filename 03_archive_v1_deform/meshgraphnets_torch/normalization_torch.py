"""Online data normalization."""

import torch
import torch.nn as nn


class Normalizer(nn.Module):
    """Feature normalizer that accumulates statistics online."""

    def __init__(self, size, max_accumulations=10**6, std_epsilon=1e-8):
        super(Normalizer, self).__init__()
        
        self.max_accumulations = max_accumulations
        self.std_epsilon = std_epsilon
        self.size = size
        
        # Create buffers for accumulating statistics
        # Using buffers instead of parameters since these shouldn't be optimized
        self.register_buffer('acc_count', torch.tensor(0.0))
        self.register_buffer('num_accumulations', torch.tensor(0.0))
        self.register_buffer('acc_sum', torch.zeros(size))
        self.register_buffer('acc_sum_squared', torch.zeros(size))
        
    def forward(self, batched_data, accumulate=True):
        """Normalizes input data and accumulates statistics."""
        original_shape = batched_data.shape
        
        # Handle 4D input: [batch_size, time_steps, num_nodes, features]
        if len(original_shape) == 4:
            # Combine batch and time dimensions
            batched_data = batched_data.view(-1, original_shape[-2], original_shape[-1])
        
        # Ensure input is now 3D: [batch_size, num_nodes, features]
        if len(batched_data.shape) != 3:
            raise ValueError(f"Expected 3D or 4D input, got shape {original_shape}")
            
        if accumulate and self.num_accumulations < self.max_accumulations:
            self._accumulate(batched_data)
            
        # Normalize using broadcasting
        mean = self._mean().view(1, 1, -1)  # [1, 1, features]
        std = self._std_with_epsilon().view(1, 1, -1)  # [1, 1, features]
        normalized = (batched_data - mean) / std
        
        # Restore original shape if input was 4D
        if len(original_shape) == 4:
            normalized = normalized.view(original_shape)
        
        return normalized
    
    def inverse(self, normalized_batch_data):
        """Inverse transformation of the normalizer."""
        original_shape = normalized_batch_data.shape
        
        # Handle 4D input: [batch_size, time_steps, num_nodes, features]
        if len(original_shape) == 4:
            # Combine batch and time dimensions
            normalized_batch_data = normalized_batch_data.view(-1, original_shape[-2], original_shape[-1])
        
        # Ensure input is now 3D: [batch_size, num_nodes, features]
        if len(normalized_batch_data.shape) != 3:
            raise ValueError(f"Expected 3D or 4D input, got shape {original_shape}")
            
        mean = self._mean().view(1, 1, -1)  # [1, 1, features]
        std = self._std_with_epsilon().view(1, 1, -1)  # [1, 1, features]
        denormalized = normalized_batch_data * std + mean
        
        # Restore original shape if input was 4D
        if len(original_shape) == 4:
            denormalized = denormalized.view(original_shape)
            
        return denormalized
    
    def _accumulate(self, batched_data):
        """Accumulate statistics from batch data."""
        with torch.no_grad():
            # Ensure input is 3D: [batch_size, num_nodes, features]
            if len(batched_data.shape) != 3:
                raise ValueError(f"Expected 3D input for accumulation, got shape {batched_data.shape}")
            
            # Flatten batch and nodes dimensions
            flat_data = batched_data.reshape(-1, self.size)  # [batch_size * num_nodes, features]
            
            # Compute statistics
            count = float(flat_data.size(0))  # Total number of node-timesteps
            data_sum = torch.sum(flat_data, dim=0)  # [features]
            squared_data_sum = torch.sum(flat_data ** 2, dim=0)  # [features]
            
            # Accumulate
            self.acc_sum += data_sum
            self.acc_sum_squared += squared_data_sum
            self.acc_count += count
            self.num_accumulations += 1
    
    def _mean(self):
        """Calculate mean from accumulated statistics."""
        safe_count = torch.maximum(self.acc_count, torch.tensor(1.0))
        return self.acc_sum / safe_count
    
    def _std_with_epsilon(self):
        """Calculate standard deviation from accumulated statistics."""
        safe_count = torch.maximum(self.acc_count, torch.tensor(1.0))
        std = torch.sqrt(self.acc_sum_squared / safe_count - self._mean()**2)
        return torch.maximum(std, torch.tensor(self.std_epsilon))