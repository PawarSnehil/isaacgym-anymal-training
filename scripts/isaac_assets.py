"""Bind the local legged_gym source to the pinned, separately licensed assets."""

import hashlib
import importlib.util
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = "8fa29acc6fd1910c3d9659eef6310bdd301cde0a"
ASSETS = Path(
    os.environ.get(
        "ANYMAL_RESOURCES",
        ROOT.parents[1] / "tmp" / ("legged_gym-" + REV) / "resources",
    )
).resolve()
URDF = ASSETS / "robots/anymal_c/urdf/anymal_c.urdf"
NET = ASSETS / "actuator_nets/anydrive_v3_lstm.pt"
NET_DIGEST = "21e596737788d7328f28513643e88775a62ef60bf31bdbd0b8fc796928bdb135"


def inspect_assets():
    robot = ET.parse(URDF)
    paths = {(URDF.parent / e.attrib["filename"]).resolve() for e in robot.iter("mesh")}
    joints = [
        e.attrib["name"]
        for e in robot.findall("joint")
        if e.attrib["type"] in ("revolute", "continuous")
    ]
    if len(joints) != 12 or not paths or not all(p.is_file() for p in paths):
        raise ValueError("Incomplete robot description or meshes")
    if hashlib.sha256(NET.read_bytes()).hexdigest() != NET_DIGEST:
        raise ValueError("Expected pinned ANYdrive actuator network")
    return {
        "revision": REV,
        "joints": sorted(joints),
        "meshes": len(paths),
        "actuator_sha256": NET_DIGEST,
    }


def register_source():
    spec = importlib.util.spec_from_file_location(
        "legged_gym", str(ROOT / "__init__.py")
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    package.LEGGED_GYM_ROOT_DIR = str(ROOT)
    package.LEGGED_GYM_ENVS_DIR = str(ROOT / "envs")


def bind_assets(env):
    assets = inspect_assets()
    if set(assets["joints"]) != set(env.init_state.default_joint_angles):
        raise ValueError("Config and URDF joint names differ")
    env.asset.file = str(URDF)
    env.control.actuator_net_file = str(NET)
    if os.getenv("ISAAC_HEADLESS_MODEL"):
        # Collision geometry and inertias are independent of the visual meshes.
        model = ET.parse(URDF)
        if model.findall(".//collision/geometry/mesh"):
            raise ValueError("Headless copy requires primitive collision geometry")
        for link in model.findall("link"):
            for visual in link.findall("visual"):
                link.remove(visual)
        dest = Path(os.environ["ISAAC_HEADLESS_MODEL"])
        model.write(dest, encoding="utf-8", xml_declaration=True)
        env.asset.file = str(dest)


def check_network():
    import torch

    report = inspect_assets()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.jit.load(str(NET), map_location=device).eval()
    batch = 64 * 12
    sample = torch.zeros(batch, 1, 2, device=device)
    sample[:, 0, 0] = torch.linspace(-0.2, 0.2, batch, device=device)
    states = tuple(torch.zeros(2, batch, 8, device=device) for _ in range(2))
    with torch.no_grad():
        for _ in range(8):
            torques, states = model(sample, states)
            if (
                torques.numel() != batch
                or not torch.isfinite(torques).all()
                or not all(tuple(v.shape) == (2, batch, 8) for v in states)
            ):
                raise ValueError("Unexpected torque or recurrent state")
    report.update(
        device=device,
        torch=torch.__version__,
        outputs=torques.numel(),
        steps=8,
        torque_span=[torques.min().item(), torques.max().item()],
    )
    print(report)
    (ROOT / "asset_check.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    check_network()
