"""The Qwen3.6 kernels target trn2 at LNC1 (campaign hardware ``trn2-lnc1``). Neuron images default to
LNC2, where the simulator rejects private-HBM kernel outputs, so pin LNC1 before any test imports nki."""
import os

os.environ["NEURON_LOGICAL_NC_CONFIG"] = "1"
