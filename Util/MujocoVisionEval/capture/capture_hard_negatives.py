"""Capture complex no-visible-ball hard negatives on the green-Trionda scene.

Covers: goal frame, white line intersections, self body/legs, shadows,
highlights, far small white objects, occluder edges, image edges and multiple
head poses. Every frame records BOTH the visible truth (segmentation bbox or
None) and the independent physical ball truth (actual world position, present
even when fully occluded). Frames never hide a real visible ball and then label
it no-ball: the visible label comes from actual object-ID pixels.

Usage (WSL):
  MUJOCO_GL=egl python capture_hard_negatives.py --repo checkouts/robocup_mujoco \
    --output green-trionda-hard-negatives \
    --soccer-mesh assets/bhuman_soccer/trionda_ball_100mm_v2.obj \
    --soccer-texture checkouts/BHumanCodeRelease/Config/Scenes/Textures/trionda.png \
    --grass-texture assets/bhuman_soccer/grass_from_bhuman.png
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--soccer-mesh", type=Path)
    ap.add_argument("--soccer-texture", type=Path)
    ap.add_argument("--grass-texture", type=Path)
    ap.add_argument("--visual-profile", type=Path)
    args = ap.parse_args()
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
        visual_profile=args.visual_profile.resolve() if args.visual_profile else None,
    )
    tree = ET.parse(scene)
    if args.visual_profile:
        appearance = json.loads(scene.with_suffix(".visual_appearance.json").read_text())
    else:
        if not (args.soccer_mesh and args.soccer_texture and args.grass_texture):
            raise ValueError("Provide --visual-profile or --soccer-mesh/--soccer-texture/--grass-texture")
        from mujoco_soccer_assets import apply_bhuman_soccer_appearance
        appearance = apply_bhuman_soccer_appearance(
            tree, args.soccer_mesh, args.soccer_texture, args.grass_texture
        )
    worldbody = tree.getroot().find("worldbody")

    # Movable visual blocker (mocap body, no physics).
    blocker_body = ET.SubElement(worldbody, "body", name="test_blocker",
                                 mocap="true", pos="0 10 1")
    ET.SubElement(blocker_body, "geom", type="box", size="0.2 0.15 0.7",
                  rgba="0.8 0.5 0.1 1", contype="0", conaffinity="0")

    def add_geom(parent, name, geom_type, size, pos, rgba, group=0):
        g = ET.SubElement(parent, "geom", name=name, type=geom_type, size=size,
                          pos=pos, rgba=rgba, contype="0", conaffinity="0",
                          group=str(group))
        return g

    # ---- white field-line strips forming L / T / cross intersections ----
    line_y = [3.2, 3.2, 3.2, 4.2, 4.2]   # two horizontal, two vertical, one diagonal-ish
    add_geom(worldbody, "line_h1", "box", "1.2 0.015 0.01", "3.2 3.2 0.01", "1 1 1 0.95")
    add_geom(worldbody, "line_h2", "box", "1.2 0.015 0.01", "3.2 4.2 0.01", "1 1 1 0.95")
    add_geom(worldbody, "line_v1", "box", "0.015 1.0 0.01", "3.5 3.2 0.01", "1 1 1 0.95")
    add_geom(worldbody, "line_v2", "box", "0.015 1.0 0.01", "2.9 4.2 0.01", "1 1 1 0.95")
    # penalty-box edge near mid distance
    add_geom(worldbody, "line_box", "box", "0.6 0.015 0.01", "2.2 3.7 0.01", "1 1 1 0.95")

    # ---- goal frame (white posts + crossbar) at 7 m ----
    for x in (-0.6, 0.6):
        add_geom(worldbody, f"goal_post_{x:+.1f}", "cylinder", "0.05 1.0", f"{x} 7.0 1.0", "1 1 1 0.95")
    add_geom(worldbody, "goal_crossbar", "box", "0.7 0.05 0.05", "0 7.0 2.0", "1 1 1 0.95")
    add_geom(worldbody, "goal_net_left", "box", "0.02 1.0 0.6", "-0.6 7.0 0.6", "0.9 0.95 1 0.6")
    add_geom(worldbody, "goal_net_right", "box", "0.02 1.0 0.6", "0.6 7.0 0.6", "0.9 0.95 1 0.6")
    add_geom(worldbody, "goal_net_back", "box", "0.65 0.02 0.6", "0 8.0 0.6", "0.9 0.95 1 0.6")

    # ---- far small white distractors ----
    far_white = [(-2.0, 5.5, 0.04), (1.8, 6.2, 0.05), (-0.9, 6.8, 0.03), (2.4, 4.8, 0.04),
                 (-2.6, 4.2, 0.06), (0.7, 5.9, 0.035)]
    for i, (x, y, r) in enumerate(far_white):
        add_geom(worldbody, f"far_white_{i}", "sphere", str(r), f"{x} {y} {r}", "1 1 1 0.9")

    tree.write(scene)
    (output / "appearance.json").write_text(json.dumps(appearance, indent=2) + "\n")

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    binding = profile.bind_model(model)
    ball = model.body("ball").id
    joint = model.body_jntadr[ball]
    ball_pos = int(model.jnt_qposadr[joint])
    ball_geoms = np.flatnonzero(model.geom_bodyid == ball)
    yaw_j = model.joint("aa_head_yaw_joint").qposadr[0]
    pitch_j = model.joint("head_pitch_joint").qposadr[0]
    cap = NativeCameraCapture(model, contract, output / "capture")
    labels = []

    def set_head(yaw, pitch):
        data.qpos[yaw_j] = yaw
        data.qpos[pitch_j] = pitch

    cases = [
        # (case, ball_xy or None, head (yaw,pitch), count, description)
        ("goal", (3.0, 0.0, 0.1), (0.0, 0.0), 8, "goal frame in view, ball on field"),
        ("goal_near_ball", (5.5, 0.4, 0.1), (0.0, 0.0), 4, "ball near goal posts"),
        ("goal_no_ball", None, (0.0, 0.0), 10, "goal frame only, no ball on field"),
        ("line_cross", (3.4, 3.4, 0.1), (0.0, 0.0), 8, "ball at line intersection"),
        ("line_no_ball", None, (0.0, 0.0), 12, "white line intersection only"),
        ("self_body", None, (0.0, -1.1), 12, "own torso/legs fill frame, no ball"),
        ("shadow", (1.2, 0.3, 0.1), (0.0, 0.0), 6, "ball with strong shadow"),
        ("highlight", (1.2, 0.3, 0.1), (0.6, -0.3), 6, "ball with specular highlight"),
        ("far_white", None, (0.0, 0.0), 12, "far small white objects, no ball"),
        ("occluder_edge", (2.4, 0.5, 0.1), (0.0, 0.0), 8, "ball partly behind blocker edge"),
        ("occluded_ball", (1.4, 0.0, 0.1), (0.0, 0.0), 8, "ball fully behind blocker (physical truth kept)"),
        ("image_edge", (3.0, 3.8, 0.1), (0.0, 0.0), 8, "ball clipped at frame edge"),
        ("head_pose", (2.2, 0.0, 0.1), (0.0, 0.0), 8, "varied head poses, ball visible"),
    ]
    OFF_FIELD = [50, -50, -10]  # far below the field: never rendered, no visible ball

    # blocker: reuse the mocap test blocker pattern; its world position controls
    # the occlusion geometry. The blocker box is 0.4 x 0.3 x 1.4 m; its bottom
    # sits on the ground (mocap z = 0.35) so it reliably covers the ball.
    blocker = model.body("test_blocker").mocapid[0]
    try:
        frame = 0
        for case, ball_xy, head, count, _desc in cases:
            for i in range(count):
                data.qpos[binding.root_qpos_address:binding.root_qpos_address + 7] = [
                    0, 0, profile.reset_base_height, 1, 0, 0, 0]
                data.qpos[list(binding.qpos_addresses)] = profile.default_joint_positions
                phase = i / max(1, count - 1)
                if case == "head_pose":
                    set_head((phase - 0.5) * 1.2, (phase - 0.5) * 0.5)
                elif case == "highlight":
                    set_head(head[0] + (phase - 0.5) * 0.2, head[1])
                elif case == "self_body":
                    set_head((phase - 0.5) * 0.3, head[1] + (phase - 0.5) * 0.2)
                else:
                    set_head(*head)
                if ball_xy is None:
                    data.qpos[ball_pos:ball_pos + 7] = OFF_FIELD + [1, 0, 0, 0]
                else:
                    x, y, z = ball_xy
                    jitter = (phase - 0.5) * 0.6 if case != "occluded_ball" else 0.0
                    data.qpos[ball_pos:ball_pos + 7] = [x, y + jitter, z, 1, 0, 0, 0]
                # blocker placement per case (offsets verified by probe_occluder.sh)
                if case == "occluder_edge":
                    # near face just in front of the ball -> partial coverage
                    data.mocap_pos[blocker] = [ball_xy[0] + 0.14 + phase * 0.12,
                                               ball_xy[1] + (phase - 0.5) * 0.5, 0.35]
                elif case == "occluded_ball":
                    # blocker center aligned with the ball -> fully hidden
                    data.mocap_pos[blocker] = [ball_xy[0] + phase * 0.04,
                                               ball_xy[1], 0.35]
                else:
                    data.mocap_pos[blocker] = [0, 10, 1]
                data.time = math.ceil(frame * 500 / 30) / 500
                mujoco.mj_forward(model, data)
                meta = cap.capture(data, frame, 0)
                if meta is None:
                    raise RuntimeError(f"capture skipped at {case} {i}")
                cap.renderer.enable_segmentation_rendering()
                segments = cap.renderer.render()
                cap.renderer.disable_segmentation_rendering()
                ys, xs = np.where(np.isin(segments[:, :, 0], ball_geoms)
                                  & (segments[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
                bbox = [int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)] if xs.size else None
                physical = None if ball_xy is None else data.xpos[ball].tolist()
                labels.append({
                    "frame_id": meta["frame_id"], "reset_id": 0, "case": case,
                    "rgb_path": meta["rgb_path"], "visible_pixels": int(xs.size),
                    "bbox": bbox, "visible_truth": bbox is not None,
                    "physical_ball_world_m": physical,
                    "physical_truth_on_field": ball_xy is not None,
                    "head_yaw_rad": float(data.qpos[yaw_j]), "head_pitch_rad": float(data.qpos[pitch_j]),
                    "distance_m": float(np.linalg.norm(data.xpos[ball] - data.cam_xpos[cap.camera_id]))
                    if ball_xy is not None else None,
                })
                frame += 1
    finally:
        cap.close()
    (output / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in labels))
    (output / "images.txt").write_text("".join(row["rgb_path"] + "\n" for row in labels))
    print(json.dumps({
        "frames": len(labels),
        "no_visible_ball": sum(not r["visible_truth"] for r in labels),
        "visible": sum(r["visible_truth"] for r in labels),
        "physical_on_field": sum(r["physical_truth_on_field"] for r in labels),
        "fully_occluded_physical": sum(not r["visible_truth"] and r["physical_truth_on_field"] for r in labels),
        "no_ball_no_physical": sum(not r["visible_truth"] and not r["physical_truth_on_field"] for r in labels),
        "by_case": {c: {"total": sum(1 for r in labels if r["case"] == c),
                        "no_visible": sum(1 for r in labels if r["case"] == c and not r["visible_truth"])}
                    for c in sorted({r["case"] for r in labels})},
    }, indent=2))


if __name__ == "__main__":
    main()
