"""Small helpers shared by the command-line entry points."""
import os
import sys


def gpu():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(main) -> None:
    main()
    # Python 3.15 + CUDA PyTorch crashes during interpreter teardown on Windows,
    # so flush and exit straight away once the work is saved.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
