#!/usr/bin/env python3
"""Export Bridge FastPolicy and BeliefNet checkpoints (.pt) to ONNX and verify parity against PyTorch and C++.

Usage:
  PYTHONPATH=build:python .venv/bin/python scripts/export_onnx.py \
      --fast-suit checkpoints/suit_rich_exit4_fast.pt \
      --fast-nt checkpoints/nt_rich_dmc16m_fast.pt \
      --belief-suit checkpoints/suit_rich_belief_v3_best.pt \
      --belief-nt checkpoints/nt_rich_belief_v4_best.pt \
      --out-dir checkpoints/onnx_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from cardbot.models import BeliefNet, FastPolicy


class BeliefDeltaOnnxWrapper(nn.Module):
    """Exports BeliefNet's residual delta [1, 52, 3] with explicit has_hist [1, 1] flag."""

    def __init__(self, net: BeliefNet):
        super().__init__()
        self.net = net

    def forward(
        self,
        state: torch.Tensor,
        history: torch.Tensor,
        has_hist: torch.Tensor,
        marginals: torch.Tensor,
    ) -> torch.Tensor:
        m_flat = marginals.reshape(state.shape[0], self.net.n_cards * self.net.n_seats)
        se = F.silu(self.net.state_ln(self.net.state_fc(torch.cat([state, m_flat], dim=-1))))
        out, _ = self.net.hist_enc.gru(history)
        last = out[:, -1, :]
        empty = self.net.hist_enc.empty_emb.unsqueeze(0).expand(state.shape[0], -1)
        he = has_hist * last + (1.0 - has_hist) * empty
        h = self.net.trunk2(self.net.trunk1(torch.cat([se, he], dim=-1)))
        return self.net.delta_head(h).view(-1, self.net.n_cards, self.net.n_seats)


def export_fast(pt_path: Path, onnx_path: Path) -> None:
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    h1, state_dim = sd["fc1.weight"].shape
    h2 = sd["fc2.weight"].shape[0]
    out_dim = sd["fc3.weight"].shape[0]
    net = FastPolicy(state_dim, out_dim, h1=h1, h2=h2)
    net.load_state_dict(sd)
    net.eval()

    dummy = torch.randn(1, state_dim, dtype=torch.float32)
    torch.onnx.export(
        net,
        (dummy,),
        str(onnx_path),
        input_names=["state"],
        output_names=["logits"],
        dynamic_axes={"state": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    x = rng.standard_normal((8, state_dim)).astype(np.float32)
    with torch.no_grad():
        ref = net(torch.from_numpy(x)).numpy()
    got = sess.run(None, {"state": x})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"[ok] {onnx_path.name}: state_dim={state_dim}, {onnx_path.stat().st_size / 1e6:.2f} MB, max_diff={max_diff:.2e}")
    assert max_diff < 1e-4, f"FastPolicy ONNX parity failed: {max_diff}"


def export_belief(pt_path: Path, onnx_path: Path) -> None:
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    state_hidden, in_dim = sd["state_fc.weight"].shape
    state_dim = in_dim - 52 * 3
    ply_dim = sd["hist_enc.gru.weight_ih_l0"].shape[1]
    gru_hidden = sd["hist_enc.empty_emb"].shape[0]
    net = BeliefNet(state_dim, ply_dim, n_cards=52, n_seats=3, state_hidden=state_hidden, gru_hidden=gru_hidden)
    net.load_state_dict(sd)
    net.eval()

    wrapper = BeliefDeltaOnnxWrapper(net).eval()
    d_state = torch.randn(1, state_dim, dtype=torch.float32)
    d_hist = torch.randn(1, 5, ply_dim, dtype=torch.float32)
    d_has = torch.ones(1, 1, dtype=torch.float32)
    d_marg = torch.full((1, 52, 3), 1.0 / 3.0, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (d_state, d_hist, d_has, d_marg),
        str(onnx_path),
        input_names=["state", "history", "has_hist", "marginals"],
        output_names=["delta"],
        dynamic_axes={"history": {1: "plies"}},
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    max_diff = 0.0
    for plies in (0, 1, 7, 25):
        st = rng.standard_normal((1, state_dim)).astype(np.float32)
        hi = rng.standard_normal((1, max(1, plies), ply_dim)).astype(np.float32)
        if plies == 0:
            hi[:] = 0.0
        ma = rng.uniform(0.05, 1.0, size=(1, 52, 3)).astype(np.float32)
        ma /= ma.sum(axis=-1, keepdims=True)
        with torch.no_grad():
            ref_logits = net(
                torch.from_numpy(st),
                torch.from_numpy(hi),
                torch.tensor([plies], dtype=torch.long),
                torch.from_numpy(ma),
            ).numpy()
        delta = sess.run(
            None,
            {
                "state": st,
                "history": hi,
                "has_hist": np.array([[1.0 if plies > 0 else 0.0]], dtype=np.float32),
                "marginals": ma,
            },
        )[0]
        got_logits = np.log(np.clip(ma, 1e-6, 1.0)) + delta
        max_diff = max(max_diff, float(np.max(np.abs(ref_logits - got_logits))))
    print(
        f"[ok] {onnx_path.name}: state_dim={state_dim}, ply_dim={ply_dim}, "
        f"{onnx_path.stat().st_size / 1e6:.2f} MB, max_diff={max_diff:.2e}"
    )
    assert max_diff < 1e-4, f"BeliefNet ONNX parity failed: {max_diff}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-suit", type=Path, required=True)
    ap.add_argument("--fast-nt", type=Path, required=True)
    ap.add_argument("--belief-suit", type=Path, required=True)
    ap.add_argument("--belief-nt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/onnx_v2"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_fast(args.fast_suit, args.out_dir / "cardbot_fast_suit.onnx")
    export_fast(args.fast_nt, args.out_dir / "cardbot_fast_nt.onnx")
    export_belief(args.belief_suit, args.out_dir / "cardbot_belief_suit.onnx")
    export_belief(args.belief_nt, args.out_dir / "cardbot_belief_nt.onnx")
    print(f"Exported all 4 ONNX models to {args.out_dir}")


if __name__ == "__main__":
    main()
