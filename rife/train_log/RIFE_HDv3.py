import torch
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW

from ..model.loss import *
from .IFNet_HDv3 import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Model:
    def __init__(self, local_rank=-1):
        self.flownet = IFNet()
        self.device()
        self.optimG = AdamW(self.flownet.parameters(), lr=1e-6, weight_decay=1e-4)
        self.epe = EPE()
        self.version = 4.25
        # self.vgg = VGGPerceptualLoss().to(device)
        self.sobel = SOBEL()
        if local_rank != -1:
            self.flownet = DDP(self.flownet, device_ids=[local_rank], output_device=local_rank)

    def train(self):
        self.flownet.train()

    def eval(self):
        self.flownet.eval()

    def device(self):
        self.flownet.to(device)

    def load_model(self, path, rank=0):
        if rank <= 0:
            parameters = load_file(path, device="cpu")
            normalized_parameters = {}
            for key, value in parameters.items():
                normalized_key = key[7:] if key.startswith("module.") else key
                if normalized_key.startswith("blocks."):
                    parts = normalized_key.split(".", 2)
                    if len(parts) != 3 or not parts[1].isdigit():
                        raise ValueError(f"Invalid RIFE block parameter name: {key}")
                    normalized_key = f"block{parts[1]}.{parts[2]}"
                if normalized_key in normalized_parameters:
                    raise ValueError(f"Duplicate model parameter after key normalization: {normalized_key}")
                normalized_parameters[normalized_key] = value
            self.flownet.load_state_dict(normalized_parameters, strict=True)

    def save_model(self, path, rank=0):
        if rank == 0:
            parameters = {
                key: value.detach().cpu().contiguous()
                for key, value in self.flownet.state_dict().items()
            }
            save_file(parameters, "{}/rife_v4.26.safetensors".format(path))

    def inference(self, img0, img1, timestep=0.5, scale=1.0):
        imgs = torch.cat((img0, img1), 1)
        scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]
        return self.flownet(imgs, timestep, scale_list, inference_only=True)

    def inference_batch(self, batch_img0, batch_img1, timesteps, scale=1.0):
        """Run RIFE once for a batch of frame pairs."""
        batch_count = batch_img0.shape[0]

        imgs = torch.cat((batch_img0, batch_img1), 1)
        scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]

        timesteps = torch.as_tensor(timesteps, device=batch_img0.device, dtype=batch_img0.dtype)
        if timesteps.numel() == 1:
            timesteps = timesteps.expand(batch_count)
        elif timesteps.numel() != batch_count:
            raise ValueError(f"Expected 1 or {batch_count} timesteps, got {timesteps.numel()}")
        timesteps = timesteps.reshape(batch_count, 1, 1, 1)

        return self.flownet(imgs, timesteps, scale_list, inference_only=True)

    def update(self, imgs, gt, learning_rate=0, mul=1, training=True, flow_gt=None):
        for param_group in self.optimG.param_groups:
            param_group["lr"] = learning_rate
        img0 = imgs[:, :3]
        img1 = imgs[:, 3:]
        if training:
            self.train()
        else:
            self.eval()
        scale = [16, 8, 4, 2, 1]
        flow, mask, merged = self.flownet(torch.cat((imgs, gt), 1), scale=scale, training=training)
        loss_l1 = (merged[-1] - gt).abs().mean()
        loss_smooth = self.sobel(flow[-1], flow[-1] * 0).mean()
        # loss_vgg = self.vgg(merged[-1], gt)
        if training:
            self.optimG.zero_grad()
            loss_G = loss_l1 + loss_cons + loss_smooth * 0.1  # noqa: F405
            loss_G.backward()
            self.optimG.step()
        else:
            flow_teacher = flow[2]  # noqa: F841
        return merged[-1], {
            "mask": mask,
            "flow": flow[-1][:, :2],
            "loss_l1": loss_l1,
            "loss_cons": loss_cons,  # noqa
            "loss_smooth": loss_smooth,
        }
