# Copyright (c) 2026, Joshua Ogunlade.
# SPDX-License-Identifier: MIT
"""Export a trained Scout Mini navigation checkpoint to ONNX for the ROS 2 controller.

Uses ActorCriticSRU.export_onnx (inputs obs / h_in / c_in, outputs actions / h_out / c_out: the format
deployment/rl_nav_controller runs), then checks the ONNX model against PyTorch act_inference over a
30-step sequence with the recurrent memory carried. Plain Python: no Isaac Sim needed.

    python scripts/export_policy.py --checkpoint logs/rsl_rl/scout_mini_navigation_ppo/<run>/model_6745.pt \
        --out exported/sru_indoor            # writes exported/sru_indoor/nav_policy.onnx
    # --rnn_type selects the memory cell of the checkpoint; only SRU policies were exported for the paper.
"""
import argparse
import os

import numpy as np
import torch

from rsl_rl.modules import ActorCriticSRU

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", required=True, help="output folder; the file is nav_policy.onnx")
ap.add_argument("--rnn_type", default="lstm_sru", choices=["lstm_sru", "lstm", "mlp", "transformer"])
a = ap.parse_args()

# Observation sizes of the Scout Mini tasks: actor 15 proprioceptive + 64*5*8 depth latent = 2575;
# critic adds the 64*7*7 height-scan latent and the time input = 5712.
ac = ActorCriticSRU(num_actor_obs=2575, num_critic_obs=5712, num_actions=2, actor_hidden_dims=[512, 256, 128],
                    critic_hidden_dims=[512, 256, 128], activation="elu", init_noise_std=1.0, rnn_type=a.rnn_type,
                    rnn_hidden_size=512, rnn_num_layers=1, dropout=0.2, num_cameras=1,
                    image_input_dims=(64, 5, 8), height_input_dims=(64, 7, 7))
ac.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
ac.eval()
os.makedirs(a.out, exist_ok=True)
ac.export_onnx(path=a.out, filename="nav_policy.onnx", normalizer=None)

import onnxruntime as ort  # noqa: E402

sess = ort.InferenceSession(os.path.join(a.out, "nav_policy.onnx"), providers=["CPUExecutionProvider"])
print("[export] inputs", [(i.name, i.shape) for i in sess.get_inputs()],
      "outputs", [(o.name, o.shape) for o in sess.get_outputs()])
g = torch.Generator().manual_seed(0)
ac.memory_a.hidden_states = None
h, c = np.zeros((1, 1, 512), np.float32), np.zeros((1, 1, 512), np.float32)
worst = 0.0
for _ in range(30):
    o = torch.randn(1, 2575, generator=g) * 0.5
    with torch.no_grad():
        ref = ac.act_inference(o)
    out, h, c = sess.run(None, {"obs": o.numpy(), "h_in": h, "c_in": c})
    worst = max(worst, float(np.abs(out - ref.numpy()).max()))
print(f"[export] ONNX vs PyTorch over 30 steps (memory carried): max |action diff| {worst:.2e}")
assert worst < 1e-4
print(f"[export] wrote {os.path.join(a.out, 'nav_policy.onnx')}")
