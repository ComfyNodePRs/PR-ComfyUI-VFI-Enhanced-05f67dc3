from collections import OrderedDict
from threading import Lock

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_BACKWARP_GRID_CACHE_SIZE = 2
backwarp_tenGrid = OrderedDict()
_backwarp_tenGrid_lock = Lock()


def warp(tenInput, tenFlow):
    k = (str(tenFlow.device), str(tenFlow.size()))
    with _backwarp_tenGrid_lock:
        grid = backwarp_tenGrid.get(k)
        if grid is None:
            tenHorizontal = (
                torch.linspace(-1.0, 1.0, tenFlow.shape[3], device=device)
                .view(1, 1, 1, tenFlow.shape[3])
                .expand(tenFlow.shape[0], -1, tenFlow.shape[2], -1)
            )
            tenVertical = (
                torch.linspace(-1.0, 1.0, tenFlow.shape[2], device=device)
                .view(1, 1, tenFlow.shape[2], 1)
                .expand(tenFlow.shape[0], -1, -1, tenFlow.shape[3])
            )
            grid = torch.cat([tenHorizontal, tenVertical], 1).to(device)
            backwarp_tenGrid[k] = grid
            if len(backwarp_tenGrid) > MAX_BACKWARP_GRID_CACHE_SIZE:
                backwarp_tenGrid.popitem(last=False)
        else:
            backwarp_tenGrid.move_to_end(k)

    tenFlow = torch.cat(
        [
            tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
            tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0),
        ],
        1,
    )

    g = (grid + tenFlow).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(
        input=tenInput, grid=g, mode="bilinear", padding_mode="border", align_corners=True
    )
