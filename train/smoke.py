"""smoke.py -- step 1's check: every tool imports, and PyTorch reaches the
Mac's GPU (MPS, Metal Performance Shaders: PyTorch's door to Apple's GPU).
The timing is one big matrix multiply, the calculation a network is made of."""
import importlib, time
for name in ["torch", "torchaudio", "demucs", "beat_this", "adtof_pytorch", "soundfile", "librosa"]:
    try:
        m = importlib.import_module(name)
        print(f"{name:14s} ok  {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"{name:14s} FAILED: {e}")
import torch
print("GPU (MPS) available:", torch.backends.mps.is_available())
n = 4096
for dev in ["cpu", "mps"]:
    a = torch.randn(n, n, device=dev); b = torch.randn(n, n, device=dev)
    (a @ b); torch.mps.synchronize() if dev == "mps" else None   # warm up
    t = time.perf_counter()
    for _ in range(10): c = a @ b
    if dev == "mps": torch.mps.synchronize()
    dt = (time.perf_counter() - t) / 10
    print(f"{dev}: {n}x{n} matrix multiply {dt*1000:7.1f} ms  = {2*n**3/dt/1e12:5.2f} trillion multiply-adds/s")
