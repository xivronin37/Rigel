import torch

print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("XPU:", torch.xpu.is_available())

if torch.xpu.is_available():
    print("GPU:", torch.xpu.get_device_name(0))
    print("GPU count:", torch.xpu.device_count())