import time
import torch

''' Lets estimate the max FLOPS we can get on MPS. We will do a simple matrix multiplication of size N x N, 
and repeat it ITERS times. We will measure the time taken and compute the FLOPS as 2 * N^3 * ITERS / time_taken. 
The factor of 2 comes from the fact that each value of the resulting multiplication involves N multiplications and N-1 additions. 
We will do this for both float32 and bfloat16 data types. '''


import torch
import time

N, ITERS = 4096, 50

# Device selection
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

# Device-agnostic synchronization
def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


print(f"Device: {device}")

# Benchmark
for dtype in [torch.float32, torch.bfloat16]:

    try:
        a = torch.randn(N, N, device=device, dtype=dtype)
        b = torch.randn(N, N, device=device, dtype=dtype)

        # Warm-up
        for _ in range(5):
            a @ b

        synchronize(device)

        # Timed iterations
        t0 = time.perf_counter()

        for _ in range(ITERS):
            a @ b

        synchronize(device)

        elapsed = time.perf_counter() - t0

        # FLOPs and throughput
        total_flops = 2 * N**3 * ITERS
        tflops = total_flops / elapsed / 1e12

        print(
            f"{dtype}: {tflops:.2f} TFLOP/s "
            f"| Time: {elapsed:.3f}s"
        )

    except (RuntimeError, NotImplementedError) as e:
        print(f"{dtype}: Not supported on {device} ({e})")


