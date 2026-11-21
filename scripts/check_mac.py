import torch

print("PyTorch:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():

    device = torch.device("mps")

    x = torch.randn(
        1024,
        1024,
        device=device
    )

    y = x @ x

    print("MPS test passed:", y.shape)

else:
    print("MPS unavailable; using CPU")