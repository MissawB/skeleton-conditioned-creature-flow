"""Exports the creature velocity network to ONNX for the browser (the Euler loop and data_scale stay outside the graph)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from models.creature_dit import CreatureDiT

INPUTS = ("x_t", "t", "joints", "parents", "presence", "joint_mask", "z")

class _Velocity(nn.Module):
    def __init__(self, dit: CreatureDiT):
        super().__init__()
        self.dit = dit

    def forward(self, x_t, t, joints, parents, presence, joint_mask, z):
        return self.dit(x_t, t, joints, parents, presence, joint_mask, z=z)

def export_velocity(dit: CreatureDiT, path: str, num_points: int = 2048, num_joints: int = 32) -> None:
    """One creature (B = 1), dynamic number of points and of joints; inputs already in data units. A shape-token model
    takes z as (1, K, z_dim)."""
    dit = dit.eval()
    example = (torch.randn(1, num_points, 3), torch.rand(1), torch.randn(1, num_joints, 3) * 0.5,
               (torch.arange(num_joints) - 1)[None], torch.ones(1, num_joints), torch.ones(1, num_joints, dtype=torch.bool),
               torch.zeros(1, dit.num_shape_tokens, dit.z_dim) if dit.num_shape_tokens else torch.zeros(1, dit.z_dim))
    points, joints = torch.export.Dim("points", min=32, max=65536), torch.export.Dim("joints", min=2, max=255)
    dynamic = {"x_t": {1: points}, "t": None, "joints": {1: joints}, "parents": {1: joints}, "presence": {1: joints},
               "joint_mask": {1: joints}, "z": None}
    with torch.no_grad():
        torch.onnx.export(_Velocity(dit), example, path, dynamo=True, dynamic_shapes=dynamic,
                          input_names=list(INPUTS), output_names=["velocity"], external_data=False)

class _Cleaner(nn.Module):
    def __init__(self, cleaner):
        super().__init__()
        self.cleaner = cleaner

    def forward(self, points):
        return self.cleaner.displace(points, points)

def export_cleaner(cleaner, path: str, num_points: int = 2048) -> None:
    """One cloud (B = 1) with a dynamic number of points; the output is the move of each point (one cleaning pass)."""
    cleaner = cleaner.eval()
    points = torch.export.Dim("points", min=64, max=65536)
    with torch.no_grad():
        torch.onnx.export(_Cleaner(cleaner), (torch.rand(1, num_points, 3) * 2 - 1,), path, dynamo=True,
                          dynamic_shapes={"points": {1: points}}, input_names=["points"], output_names=["displacement"],
                          external_data=False)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/axl_config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="bench/webgpu/model.onnx")
    parser.add_argument("--sample-out", default="bench/webgpu/sample.json")
    args = parser.parse_args()
    import numpy as np
    import yaml
    from data.axl.dataset import AXLDataset, collate_skeletons
    from scripts.evaluate_axl import load_flow
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    fm = load_flow(cfg, args.checkpoint, "cpu")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    export_velocity(fm.model.dit, args.out)

    # One test creature with its code and the PyTorch cloud for a fixed noise, to check the browser against
    np.random.seed(0)
    ds = AXLDataset(cfg["data"]["cache_dir"], "test", num_points=2048, augment=False)
    batch = collate_skeletons([ds[0]])
    z = fm.encode(batch["points"])
    noise = torch.randn(1, 2048, 3, generator=torch.Generator().manual_seed(0))
    s = fm.model.data_scale
    x = noise.clone()
    joints = batch["joints"] * s
    with torch.no_grad():
        for i in range(10):
            t = torch.full((1,), i / 10)
            x = x + fm.model.dit(x, t, joints, batch["parents"], batch["presence"], batch["joint_mask"], z=z) / 10
    sample = {"data_scale": float(s), "joints": batch["joints"][0].tolist(), "parents": batch["parents"][0].tolist(),
              "presence": batch["presence"][0].tolist(), "z": z[0].tolist(), "noise": noise[0].tolist(),
              "reference": (x / s)[0].tolist(), "num_steps": 10}
    with open(args.sample_out, "w", encoding="utf-8") as f:
        json.dump(sample, f)
    print(f"Exported {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB) and {args.sample_out}")

if __name__ == "__main__":
    main()
