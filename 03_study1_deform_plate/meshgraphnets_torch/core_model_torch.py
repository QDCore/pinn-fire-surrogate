"""Core learned graph net model in PyTorch."""

import collections
import torch
import torch.nn as nn
import torch.nn.functional as F

EdgeSet = collections.namedtuple('EdgeSet', ['name', 'features', 'senders',
                                           'receivers'])
MultiGraph = collections.namedtuple('Graph', ['node_features', 'edge_sets'])


class MLP(nn.Module):
    """Multi-layer perceptron with layer normalization."""
    def __init__(self, input_size, hidden_size, output_size, num_layers, layer_norm=True):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(nn.Linear(input_size, hidden_size))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hidden_size, hidden_size))
        
        # Output layer
        self.layers.append(nn.Linear(hidden_size, output_size))
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(output_size) if layer_norm else None
        
    def forward(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = F.relu(layer(x))
        x = self.layers[-1](x)
        if self.layer_norm is not None:
            x = self.layer_norm(x)
        return x


class GraphNetBlock(nn.Module):
    """Multi-Edge Interaction Network with residual connections."""
    
    def __init__(self, input_size, hidden_size, num_layers):
        super(GraphNetBlock, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
    def _make_mlp(self, device):
        return MLP(self.input_size * 3, self.hidden_size, self.hidden_size, self.num_layers).to(device)
        
    def _update_edge_features(self, node_features, edge_set):
        """Aggregrates node features, and applies edge function."""
        sender_features = node_features[edge_set.senders]
        receiver_features = node_features[edge_set.receivers]
        features = torch.cat([sender_features, receiver_features, edge_set.features], dim=-1)
        
        edge_fn = self._make_mlp(node_features.device)
        return edge_fn(features)

    def _update_node_features(self, node_features, edge_sets):
        """Aggregrates edge features, and applies node function."""
        num_nodes = node_features.size(0)
        features = [node_features]
        
        for edge_set in edge_sets:
            agg_features = torch.zeros(num_nodes, edge_set.features.size(1)).to(node_features.device)
            agg_features.index_add_(0, edge_set.receivers, edge_set.features)
            features.append(agg_features)
            
        node_fn = MLP(
            sum(f.size(1) for f in features),
            self.hidden_size,
            self.hidden_size,
            self.num_layers
        ).to(node_features.device)
        return node_fn(torch.cat(features, dim=-1))

    def forward(self, graph):
        """Applies GraphNetBlock and returns updated MultiGraph."""
        # apply edge functions
        new_edge_sets = []
        for edge_set in graph.edge_sets:
            updated_features = self._update_edge_features(graph.node_features, edge_set)
            new_edge_sets.append(edge_set._replace(features=updated_features))

        # apply node function
        new_node_features = self._update_node_features(graph.node_features, new_edge_sets)

        # add residual connections
        new_node_features = new_node_features + graph.node_features
        new_edge_sets = [es._replace(features=es.features + old_es.features)
                        for es, old_es in zip(new_edge_sets, graph.edge_sets)]
        
        return MultiGraph(new_node_features, new_edge_sets)


class EncodeProcessDecode(nn.Module):
    """Encode-Process-Decode GraphNet model."""

    def __init__(self,
                 input_size,
                 output_size,
                 latent_size,
                 num_layers,
                 message_passing_steps):
        super(EncodeProcessDecode, self).__init__()
        self.input_size = input_size
        self.latent_size = latent_size
        self.output_size = output_size
        self.num_layers = num_layers
        self.message_passing_steps = message_passing_steps

        # Create encoder networks
        self.node_encoder = MLP(input_size, latent_size, latent_size, num_layers)
        self.edge_encoders = nn.ModuleDict()  # Will be populated during forward pass
        
        # Create processor (GraphNetBlock)
        self.processor = GraphNetBlock(latent_size, latent_size, num_layers)
        
        # Create decoder network
        self.decoder = MLP(latent_size, latent_size, output_size, num_layers, layer_norm=False)

    def _encode(self, graph):
        """Encodes node and edge features into latent features."""
        node_latents = self.node_encoder(graph.node_features)
        
        new_edge_sets = []
        for edge_set in graph.edge_sets:
            if edge_set.name not in self.edge_encoders:
                self.edge_encoders[edge_set.name] = MLP(
                    edge_set.features.size(1),
                    self.latent_size,
                    self.latent_size,
                    self.num_layers
                ).to(edge_set.features.device)
            
            latent = self.edge_encoders[edge_set.name](edge_set.features)
            new_edge_sets.append(edge_set._replace(features=latent))
            
        return MultiGraph(node_latents, new_edge_sets)

    def forward(self, graph):
        """Encodes and processes a multigraph, and returns node features."""
        latent_graph = self._encode(graph)
        
        for _ in range(self.message_passing_steps):
            latent_graph = self.processor(latent_graph)
            
        return self.decoder(latent_graph.node_features)