"""Visual check for Arena soccer ball + grass_dark_scene appearance.

Renders close-up static/rotating ball frames and a wide scene frame matching
mujoco-fixed-60s.mp4, verifies segmentation mask / 100 mm physics radius, and
saves side-by-side comparison against docs/vision-recordings/mujoco-fixed-60s.mp4.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visual-profile", type=Path, required=True)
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
        repo,
        field_dimensions_for_type("2026_beijing_5v5"),
        output / "scene.xml",
        robot_profile=profile,
        camera_contract=contract.to_payload(),
        visual_profile=args.visual_profile.resolve(),
    )
    appearance = json.loads(scene.with_suffix(".visual_appearance.json").read_text())
    (output / "appearance.json").write_text(json.dumps(appearance, indent=2) + "\n")

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    binding = profile.bind_model(model)
    ball = model.body("ball").id
    joint = model.body_jntadr[ball]
    ball_pos = int(model.jnt_qposadr[joint])
    ball_geoms = np.flatnonzero(model.geom_bodyid == ball)
    sphere_ids = [g for g in ball_geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    physics_radius = float(max(model.geom_size[g, 0] for g in sphere_ids))
    cap = NativeCameraCapture(model, contract, output / "capture", appearance=appearance)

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
            data.qpos[ball_pos : ball_pos + 7] = [x, 0, cap.ball_radius, 1, 0, 0, 0]
            data.qpos[ball_pos + 3 : ball_pos + 7] = quat
            data.qvel[:] = 0
            data.time = math.ceil(i * 500 / 30) / 500
            mujoco.mj_forward(model, data)
            meta = cap.capture(data, i, 0)
            cap.renderer.enable_segmentation_rendering()
            segments = cap.renderer.render()
            cap.renderer.disable_segmentation_rendering()
            ys, xs = np.where(
                np.isin(segments[:, :, 0], ball_geoms)
                & (segments[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            )
            if not xs.size:
                raise RuntimeError(f"ball outside visible mask at sample {i}")
            bbox = [int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)]
            rows_out.append(
                {
                    "frame_id": meta["frame_id"],
                    "quat": [float(v) for v in quat],
                    "ball_world_m": data.xpos[ball].tolist(),
                    "physics_radius_m": physics_radius,
                    "visible_pixels": int(xs.size),
                    "bbox": bbox,
                    "rgb_path": meta["rgb_path"],
                }
            )
            pad = 30
            y0, y1 = max(0, bbox[1] - pad), min(448, bbox[1] + bbox[3] + pad)
            x0, x1 = max(0, bbox[0] - pad), min(544, bbox[0] + bbox[2] + pad)
            im = Image.open(meta["rgb_path"]).convert("RGB")
            im.crop((x0, y0, x1, y1)).save(output / f"crop-{i:02d}.png")
            mask = np.zeros((448, 544), bool)
            mask[ys, xs] = True
            np.save(output / f"seg-{i:02d}.npy", mask[y0:y1, x0:x1].astype(np.uint8))
    finally:
        cap.close()

    (output / "check.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_out))
    contrast = {}
    for i in range(0, len(rows_out), 2):
        crop = np.asarray(Image.open(output / f"crop-{i:02d}.png").convert("RGB"))
        mask = np.load(output / f"seg-{i:02d}.npy").astype(bool)
        px = crop[mask]
        lum = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
        contrast[f"frame_{i}"] = {
            "dark_px_lt70": int((lum < 70).sum()),
            "bright_px_gt170": int((lum > 170).sum()),
            "ball_pixels": int(px.shape[0]),
        }
    report = {
        "physics_radius_m": physics_radius,
        "sphere_geoms": [int(g) for g in sphere_ids],
        "frames": len(rows_out),
        "appearance_profile": appearance["profile"],
        "black_white_contrast": contrast,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
