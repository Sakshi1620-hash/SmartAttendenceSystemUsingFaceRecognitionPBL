import numpy as np
import pickle
import ast

def serialize_embedding(embedding):
    """Convert numpy array to string for DB storage"""
    # Keep it as string to match your existing DB
    return str(list(embedding))

def deserialize_embedding(embedding_data):
    """Convert stored embedding (string or bytes) back to numpy array"""
    if isinstance(embedding_data, (bytes, bytearray)):
        # Try to decode bytes to string
        embedding_data = embedding_data.decode(errors='ignore')
    
    # Now it’s a string like "[0.12, 0.45, ...]"
    try:
        return np.array(ast.literal_eval(embedding_data))
    except Exception as e:
        print("⚠️ Deserialization error:", e)
        return np.array([])
