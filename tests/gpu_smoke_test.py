"""GPU smoke test — verifies the full SEET pipeline runs on CUDA."""

import os, sys
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("SKIP: No CUDA device found.")
    exit(0)

print(f"CUDA device: {torch.cuda.get_device_name(0)}")

# Switch the global device to CUDA.
from seet.core import numeric
numeric.set_device("cuda")
print(f"Global device set to: {numeric.get_device()}")

# Verify that core constants live on the correct device.
assert numeric.T0.device.type == "cuda", f"T0 on {numeric.T0.device}"
assert numeric.T1.device.type == "cuda", f"T1 on {numeric.T1.device}"
assert numeric.TPI.device.type == "cuda", f"TPI on {numeric.TPI.device}"
print("Core constants on CUDA: OK")

# Build a default scene (device + user + scene) and exercise the pipeline.
import seet.scene as scene
import seet.core as core

et_scene = scene.SceneModel()
dev = et_scene.device
usr = et_scene.user
print("Scene created on CUDA: OK")

# Generate glints (the bread-and-butter eye-tracking operation).
camera = dev.subsystems[0].cameras[0]
glints = et_scene.generate_glints_inOther(
    other_node=camera, subsystem_index=0, camera_index=0
)
num_visible = sum(1 for g in glints if g is not None)
print(f"Glints generated: {len(glints)} total, {num_visible} visible — OK")

# Generate refracted pupil.
pupil_pts, _ = et_scene.generate_refracted_pupil_inOther(
    other_node=camera, subsystem_index=0, camera_index=0, num_points=12
)
num_pupil = sum(1 for p in pupil_pts if p is not None)
print(f"Refracted pupil points: {num_pupil}/{len(pupil_pts)} visible — OK")

# Verify a tensor stays on CUDA throughout.
eye = usr.eyes[0]
gaze = eye.get_gaze_direction_inOther(et_scene)
assert gaze.device.type == "cuda", f"Gaze direction on {gaze.device}"
print(f"Gaze direction tensor on CUDA: OK  ({gaze.cpu().tolist()})")

# Switch back to CPU and confirm constants move.
numeric.set_device("cpu")
assert numeric.T0.device.type == "cpu"
print("Switched back to CPU: OK")

print("\n=== GPU SMOKE TEST PASSED ===")
