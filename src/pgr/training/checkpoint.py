"""Staged checkpoint and report I/O."""
import json
import torch


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def save_checkpoint(path, payload):
    torch.save(payload, path)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)
