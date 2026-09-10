"""Commonly used data structures and functions."""

import enum
import torch


class NodeType(enum.IntEnum):
    NORMAL = 0
    OBSTACLE = 1
    AIRFOIL = 2
    HANDLE = 3
    INFLOW = 4
    OUTFLOW = 5
    WALL_BOUNDARY = 6
    SIZE = 9


def triangles_to_edges(faces):
    """Computes mesh edges from triangles."""
    # collect edges from triangles
    edges = torch.cat([
        faces[:, 0:2],
        faces[:, 1:3],
        torch.stack([faces[:, 2], faces[:, 0]], dim=1)
    ], dim=0)
    
    # sort edges for consistency
    receivers = torch.min(edges, dim=1)[0]
    senders = torch.max(edges, dim=1)[0]
    
    # create unique identifier for each edge
    packed_edges = torch.stack([senders, receivers], dim=1)
    
    # remove duplicates
    unique_edges = torch.unique(packed_edges, dim=0)
    senders, receivers = unique_edges[:, 0], unique_edges[:, 1]
    
    # create two-way connectivity
    return (torch.cat([senders, receivers], dim=0),
            torch.cat([receivers, senders], dim=0))