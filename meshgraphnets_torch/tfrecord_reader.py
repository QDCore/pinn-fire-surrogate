"""TFRecord reader implementation."""
import struct
import numpy as np
from typing import Dict, Any, Iterator
import google.protobuf.internal.decoder as decoder

def _read_record_size(file) -> int:
    """Read the size of the next record."""
    size_bytes = file.read(8)
    if not size_bytes or len(size_bytes) != 8:
        return None
    return struct.unpack('<Q', size_bytes)[0]

def _read_data(file, size: int) -> bytes:
    """Read the next 'size' bytes of data."""
    data = file.read(size)
    if not data or len(data) != size:
        return None
    return data

class TFRecordIterator:
    """Iterator for TFRecord files."""
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.file = open(file_path, 'rb')
        
    def __iter__(self):
        return self
        
    def __next__(self) -> Dict[str, bytes]:
        try:
            # Read record length
            length = _read_record_size(self.file)
            if length is None:
                self.file.close()
                raise StopIteration
                
            # Read data
            data = _read_data(self.file, length)
            if data is None:
                self.file.close()
                raise StopIteration
                
            # Skip CRC (4 bytes)
            self.file.read(4)
            
            # Parse features
            features = {}
            pos = 0
            
            while pos < len(data):
                tag_bytes = data[pos:pos+1]
                if not tag_bytes:
                    break
                    
                tag = tag_bytes[0]
                pos += 1
                
                field_number = tag >> 3
                wire_type = tag & 0x07
                
                if wire_type == 2:  # Length-delimited
                    value, pos = decoder._DecodeVarint(data, pos)
                    feature_data = data[pos:pos+value]
                    pos += value
                    
                    # Map field numbers to feature names
                    if field_number == 1:
                        features['cells'] = feature_data
                    elif field_number == 2:
                        features['node_type'] = feature_data
                    elif field_number == 3:
                        features['mesh_pos'] = feature_data
                    elif field_number == 4:
                        features['world_pos'] = feature_data
                    elif field_number == 5:
                        features['stress'] = feature_data
            
            return features
            
        except Exception as e:
            print(f"Error reading TFRecord: {e}")
            self.file.close()
            raise StopIteration
            
    def __del__(self):
        if hasattr(self, 'file'):
            self.file.close()