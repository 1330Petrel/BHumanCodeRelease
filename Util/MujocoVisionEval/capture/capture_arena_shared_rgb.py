"""Generate 96-frame shared RGB dataset with Arena soccer visual profile.

Matches checkouts/robocup_mujoco/scripts/generate_week10_dataset.py frame-for-frame
in robot pose, head trajectory, ball trajectory, occluder and 30 Hz capture schedule,
while applying the official Arena soccer ball + grass_dark_scene.png profile.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visual-profile", type=Path, required=True)
    parser.add_argument("--frames-per-case", type=int, default=12)
    args = parser.parse_args()

    repo = args.repo.resolve()
    output = args.output.resolve()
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
        repo,
        field_dimensions_for_type("2026_beijing_5v5"),
        output / "scene.xml",
        robot_profile=profile,
        camera_contract=contract.to_payload(),
        visual_profile=args.visual_profile.resolve(),
    )
    appearance = json.loads(scene.with_suffix(".visual_appearance.json").read_text())
    tree = ET.parse(scene)
    body = ET.SubElement(
        tree.getroot().find("worldbody"),
        "body",
        name="test_blocker",
        mocap="true",
        pos="0 10 1",
    )
    ET.SubElement(
        body,
        "geom",
        type="box",
        size="0.2 0.15 0.7",
        rgba="0.8 0.5 0.1 1",
        contype="0",
        conaffinity="0",
    )
    tree.write(scene)
    (output / "appearance.json").write_text(json.dumps(appearance, indent=2) + "\n")

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    binding = profile.bind_model(model)
    ball = model.body("ball").id
    ball_qpos = int(model.jnt_qposadr[model.body_jntadr[ball]])
    ball_geoms = np.flatnonzero(model.geom_bodyid == ball)
    blocker = model.body("test_blocker").mocapid[0]
    yaw = model.joint("aa_head_yaw_joint").qposadr[0]
    cap = NativeCameraCapture(model, contract, output / "capture", appearance=appearance)
    labels = []
    cases = [
        "near",
        "mid",
        "far",
        "head_motion",
        "partial_occlusion",
        "occluded",
        "no_ball",
        "edge",
    ]
    try:
        for case in cases:
            for index in range(args.frames_per_case):
                phase = index / max(1, args.frames_per_case - 1)
                data.qpos[binding.root_qpos_address : binding.root_qpos_address + 7] = [
                    0, 0, profile.reset_base_height, 1, 0, 0, 0,
                ]
                data.qpos[list(binding.qpos_addresses)] = profile.default_joint_positions
                data.qpos[yaw] = (phase - 0.5) * 0.8 if case == "head_motion" else 0
                x = {"near": 0.9, "far": 7.0}.get(case, 3.0)
                y = 3.8 if case == "edge" else 0.1 * math.sin(phase * 2 * math.pi)
                z = -10 if case == "no_ball" else 0.1
                data.qpos[ball_qpos : ball_qpos + 7] = [x, y, z, 1, 0, 0, 0]
                data.mocap_pos[blocker] = (
                    [1.6, 0.16 if case == "partial_occlusion" else 0, 0.7]
                    if case in {"occluded", "partial_occlusion"}
                    else [0, 10, 1]
                )
                data.time = math.ceil(len(labels) * 500 / 30) / 500
                mujoco.mj_forward(model, data)
                metadata = cap.capture(data, round(data.time * 500), 0)
                assert metadata is not None
                cap.renderer.enable_segmentation_rendering()
                segments = cap.renderer.render()
                cap.renderer.disable_segmentation_rendering()
                ys, xs = np.where(
                    np.isin(segments[:, :, 0], ball_geoms)
                    & (segments[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                )
                bbox = (
                    [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
                    if xs.size
                    else None
                )
                labels.append(
                    {
                        "frame_id": metadata["frame_id"],
                        "reset_id": 0,
                        "case": case,
                        "rgb_path": metadata["rgb_path"],
                        "visible_pixels": int(xs.size),
                        "bbox": bbox,
                        "distance_m": float(np.linalg.norm(data.xpos[ball] - data.cam_xpos[cap.camera_id])),
                    }
                )
    finally:
        cap.close()
    (output / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in labels))
    (output / "images.txt").write_text("".join(row["rgb_path"] + "\n" for row in labels))
    print(
        json.dumps(
            {
                "frames": len(labels),
                "cases": {
                    case: sum(row["visible_pixels"] > 0 for row in labels if row["case"] == case)
                    for case in cases
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
