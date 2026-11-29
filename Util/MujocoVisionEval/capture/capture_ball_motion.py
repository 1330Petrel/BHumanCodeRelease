"""Add static and MuJoCo-integrated rolling samples to the week 11 dataset."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demo-grid", action="store_true")
    parser.add_argument("--soccer-texture", type=Path)
    parser.add_argument("--soccer-mesh", type=Path)
    parser.add_argument("--grass-texture", type=Path)
    parser.add_argument("--visual-profile", type=Path)
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    output.mkdir(parents=True)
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
        visual_profile=args.visual_profile.resolve() if args.visual_profile else None,
    )
    appearance = {"variant": "native", "asset_sha256": {}, "green_floor_rgba": None}
    if args.visual_profile:
        appearance = json.loads(scene.with_suffix(".visual_appearance.json").read_text())
    elif args.soccer_mesh or args.grass_texture:
        if not (args.soccer_mesh and args.soccer_texture and args.grass_texture):
            raise ValueError("B-Human appearance needs --soccer-mesh, --soccer-texture and --grass-texture")
        from mujoco_soccer_assets import apply_bhuman_soccer_appearance
        tree = ET.parse(scene)
        appearance = apply_bhuman_soccer_appearance(
            tree, args.soccer_mesh, args.soccer_texture, args.grass_texture
        )
        tree.write(scene)
    elif args.soccer_texture:
        texture = args.soccer_texture.resolve()
        if not texture.is_file():
            raise FileNotFoundError(texture)
        tree = ET.parse(scene)
        asset = tree.getroot().find("asset")
        faces = {
            f"file{face}": str(texture)
            for face in ["left", "right", "up", "down", "front", "back"]
        }
        ET.SubElement(asset, "texture", name="evaluation_soccer", type="cube", **faces)
        ET.SubElement(asset, "material", name="evaluation_soccer",
                      texture="evaluation_soccer", texuniform="true")
        ball = tree.getroot().find("worldbody").find("body[@name='ball']")
        for geom in ball.findall("geom"):
            geom.set("material", "evaluation_soccer")
        for geom in tree.getroot().find("worldbody").findall("geom"):
            if geom.attrib.get("type") == "plane":
                geom.attrib.pop("material", None)
                geom.set("rgba", "0.12 0.38 0.10 1")
        tree.write(scene)
        appearance = {
            "variant": "soccer",
            "texture_source": str(texture),
            "texture_generation": "OpenAI image_gen, original local albedo; repeated on six cube faces",
            "asset_sha256": {str(texture): hashlib.sha256(texture.read_bytes()).hexdigest()},
            "green_floor_rgba": [0.12, 0.38, 0.10, 1],
        }
    (output / "appearance.json").write_text(json.dumps(appearance, indent=2) + "\n")
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    binding = profile.bind_model(model)
    base = binding.root_qpos_address
    ball = model.body("ball").id
    joint = model.body_jntadr[ball]
    ball_pos = int(model.jnt_qposadr[joint])
    ball_vel = int(model.jnt_dofadr[joint])
    ball_geoms = np.flatnonzero(model.geom_bodyid == ball)
    cap = NativeCameraCapture(model, contract, output / "capture")
    labels = []
    try:
        cases = ("demo_near_grid",) if args.demo_grid else ("static", "rolling")
        poses = list(itertools.product((0.84, 0.88, 0.90, 0.92, 0.96, 1.0),
                                       (-0.11, -0.09, -0.06, -0.03, 0, 0.03, 0.055, 0.08, 0.10)))
        for case in cases:
            first_step = math.ceil(len(labels) / 30 / model.opt.timestep)
            data.qpos[base:base + 7] = [0, 0, profile.reset_base_height, 1, 0, 0, 0]
            data.qpos[list(binding.qpos_addresses)] = profile.default_joint_positions
            frozen = data.qpos[:ball_pos].copy()
            data.qpos[ball_pos:ball_pos + 7] = [2, 0.25, cap.ball_radius, 1, 0, 0, 0]
            data.qvel[:] = 0
            if case == "rolling":
                data.qvel[ball_vel:ball_vel + 6] = [1.5, 0, 0, 0, 1.5 / cap.ball_radius, 0]
            data.time = first_step * model.opt.timestep
            mujoco.mj_forward(model, data)

            for index in range(len(poses) if args.demo_grid else 12):
                step = math.ceil(len(labels) / 30 / model.opt.timestep)
                if args.demo_grid:
                    data.qpos[ball_pos:ball_pos + 2] = poses[index]
                if case == "rolling":
                    for _ in range(step - round(data.time / model.opt.timestep)):
                        mujoco.mj_step(model, data)
                        data.qpos[:ball_pos] = frozen
                        data.qvel[:ball_vel] = 0
                data.time = step * model.opt.timestep
                mujoco.mj_forward(model, data)
                meta = cap.capture(data, step, 0)
                if meta is None:
                    raise RuntimeError(f"Capture skipped at {case} sample {index}")
                cap.renderer.enable_segmentation_rendering()
                segments = cap.renderer.render()
                cap.renderer.disable_segmentation_rendering()
                ys, xs = np.where(np.isin(segments[:, :, 0], ball_geoms)
                                  & (segments[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
                if not xs.size:
                    raise RuntimeError(f"The ball is outside the visible mask at {case} sample {index}")
                labels.append({
                    "frame_id": meta["frame_id"], "reset_id": 0, "case": case,
                    "rgb_path": meta["rgb_path"], "visible_pixels": int(xs.size),
                    "bbox": [int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)],
                    "distance_m": float(np.linalg.norm(data.xpos[ball] - data.cam_xpos[cap.camera_id])),
                    "ball_velocity_world_m_s": data.qvel[ball_vel:ball_vel + 3].tolist(),
                    "ball_angular_velocity_rad_s": data.qvel[ball_vel + 3:ball_vel + 6].tolist(),
                })
    finally:
        cap.close()
    (output / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in labels))
    (output / "images.txt").write_text("".join(row["rgb_path"] + "\n" for row in labels))


if __name__ == "__main__":
    main()
