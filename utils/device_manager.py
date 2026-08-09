import torch

def get_device():
    """Returns CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def to_device(data):
    """Moves tensors or models to the available device."""
    return data.to(get_device())

def clear_vram():
    """Manual trigger to clear unused GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()