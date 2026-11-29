"""Visual check for the fixed Trionda ball UV mapping.

Renders a close-up static ball and a rotating-ball sequence using the B-Human
mesh + trionda.png + grass appearance with the OBJ vertex UVs (texuniform off).
Writes PNGs, cropped segmentation masks, physics checks and a panel-color report.

Usage (WSL, from the week11 directory):
  MUJOCO_GL=egl python check_trionda_appearance.py \
    --repo checkouts/robocup_mujoco --output <dir> \
    --soccer-mesh assets/bhuman_soccer/trionda_ball_100mm_v2.obj \
    --soccer-texture <B-Human>/Config/Scenes/Textures/trionda.png \
    --grass-texture <B-Human>/Config/Scenes/Textures/grass.jpg
"""

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soccer-mesh", type=Path, required=True)
    parser.add_argument("--soccer-texture", type=Path, required=True)
    parser.add_argument("--grass-texture", type=Path, required=True)
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    from mujoco_runtime.camera_contract import default_camera_contract
    from mujoco_runtime.field_dimensions import field_dimensions_for_type
    from mujoco_runtime.native_camera import NativeCameraCapture
    from mujoco_runtime.robot_profiles import resolve_robot_profile
    from mujoco_runtime.scene_builder import generate_single_scene_xml

    profile = resolve_robot_profile(repo, "t2")
    contract = default_camera_contract(profile.camera)
    scene = generate_single_scene_xml(
        repo, field_dimensions_for_type("2026_beijing_5v5"), output / "scene.xml",
        robot_profile=profile, camera_contract=contract.to_payload(),
    )
    from mujoco_soccer_assets import apply_bhuman_soccer_appearance
    tree = ET.parse(scene)
    appearance = apply_bhuman_soccer_appearance(
        tree, args.soccer_mesh, args.soccer_texture, args.grass_texture
    )
    tree.write(scene)
    (output / "appearance.json").write_text(json.dumps(appearance, indent=2) + "\n")

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    binding = profile.bind_model(model)
    ball = model.body("ball").id
    joint = model.body_jntadr[ball]
    ball_pos = int(model.jnt_qposadr[joint])
    ball_geoms = np.flatnonzero(model.geom_bodyid == ball)
    sphere_ids = [g for g in ball_geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    mesh_ids = [g for g in ball_geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    physics_radius = float(max(model.geom_size[g, 0] for g in sphere_ids))
    cap = NativeCameraCapture(model, contract, output / "capture")
    (output / "capture").mkdir(parents=True, exist_ok=True)

    quats = [
        (1.0, 0.0, 0.0, 0.0),
        (np.cos(np.pi / 8), np.sin(np.pi / 8), 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0),
        (np.cos(np.pi / 3), np.sin(np.pi / 3), 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (np.cos(2 * np.pi / 3), 0.0, np.sin(2 * np.pi / 3), 0.0),
        (np.cos(np.pi / 6), 0.0, np.sin(np.pi / 6), 0.0),
    ]
    rows_out = []
    try:
        for i, quat in enumerate(quats):
            x = 0.7 if i % 2 == 0 else 1.6
            data.qpos[list(binding.qpos_addresses)] = profile.default_joint_positions
            data.qpos[ball_pos:ball_pos + 7] = [x, 0, cap.ball_radius, 1, 0, 0, 0]
            data.qpos[ball_pos + 3:ball_pos + 7] = quat
            data.qvel[:] = 0
            # Schedule capture on the same 500 Hz simulation grid the dataset
            # generator uses, advancing one 30 Hz camera period per frame.
            data.time = math.ceil(i * 500 / 30) / 500
            mujoco.mj_forward(model, data)
            meta = cap.capture(data, i, 0)
            cap.renderer.enable_segmentation_rendering()
            segments = cap.renderer.render()
            cap.renderer.disable_segmentation_rendering()
            ys, xs = np.where(np.isin(segments[:, :, 0], ball_geoms)
                              & (segments[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
            if not xs.size:
                raise RuntimeError(f"ball outside visible mask at sample {i}")
            bbox = [int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)]
            rows_out.append({
                "frame_id": meta["frame_id"], "quat": [float(v) for v in quat],
                "ball_world_m": data.xpos[ball].tolist(),
                "physics_radius_m": physics_radius, "visible_pixels": int(xs.size),
                "bbox": bbox, "rgb_path": meta["rgb_path"],
            })
            pad = 30
            y0, y1 = max(0, bbox[1] - pad), min(448, bbox[1] + bbox[3] + pad)
            x0, x1 = max(0, bbox[0] - pad), min(544, bbox[0] + bbox[2] + pad)
            im = Image.open(meta["rgb_path"]).convert("RGB")
            crop = im.crop((x0, y0, x1, y1))
            crop.save(output / f"crop-{i:02d}.png")
            mask = np.zeros((448, 544), bool)
            mask[ys, xs] = True
            np.save(output / f"seg-{i:02d}.npy", mask[y0:y1, x0:x1].astype(np.uint8))
            (output / f"crop-box-{i:02d}.json").write_text(
                json.dumps({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "bbox": bbox}))
    finally:
        cap.close()

    (output / "check.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_out))

    report = {
        "physics_radius_m": physics_radius,
        "mesh_geoms": [int(g) for g in mesh_ids],
        "sphere_geoms": [int(g) for g in sphere_ids],
        "frames": len(rows_out),
        "appearance_variant": appearance["variant"],
        "panels_per_static_frame": {},
    }
    for i in range(0, len(rows_out), 2):
        crop = np.asarray(Image.open(output / f"crop-{i:02d}.png").convert("RGB"))
        mask = np.load(output / f"seg-{i:02d}.npy").astype(bool)
        if mask.shape != (crop.shape[0], crop.shape[1]):
            raise RuntimeError(f"mask/crop mismatch at frame {i}")
        px = crop[mask]
        r = px[:, 0].astype(int); g = px[:, 1].astype(int); b = px[:, 2].astype(int)
        red = int(((r > 160) & (g < 120) & (b < 120)).sum())
        green = int(((g > 140) & (r < 120) & (b < 120)).sum())
        blue = int(((b > 140) & (r < 120) & (g < 160)).sum())
        white = int(((r > 180) & (g > 180) & (b > 180)).sum())
        report["panels_per_static_frame"][f"frame_{i}"] = {
            "red_px": red, "green_px": green, "blue_px": blue, "white_px": white,
            "ball_pixels": int(px.shape[0]),
        }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
