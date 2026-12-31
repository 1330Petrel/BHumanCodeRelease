"""Exercise a real MujocoK1 process with deterministic RGB8 and standing K1 sensors."""
import argparse
import hashlib
import json
import math
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from threading import Timer

ROOT = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 544, 448
RGB_BYTES = WIDTH * HEIGHT * 3
CAMERA = (WIDTH, HEIGHT, 300, 300, 272, 224, 80, 0, 550, .6, 0, .8, 0, 1, 0, -.8, 0, .6)
POSE = (0, .32, 0, .14, 0, 0, 0, -.14, 0, 0) + (0, 0, -.28, .56, -.28, 0) * 2
SENSORS = (9.81, 9.81, 0, 0, 9.81, 0, 0, 0, 0, 0, 0, *POSE, *([0] * 44))
# Motion at 80 ms brackets the first exposure. At 900 ms the second is older
# than the complete 75-sample K1 history (160..900 ms).
EXPOSURES = {8: 75, 90: 85}
# Independent full-range, clipped chroma block averages for the two gradients.
PACKED = {422: ["00ea2af3a94e9861", "002ef419a1098432"],
          420: ["c3844373ec189392", "b61fafe776f4a01a"]}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def gradient(offset):
    return bytes(channel & 255 for y in range(HEIGHT) for x in range(WIDTH)
                 for channel in (x + y + offset, 3 * y + 2 * x, 5 * x - y - offset))


def header(step, capture=None, chroma=422):
    tick = step, step * 10
    action = ("STEP", *tick) if capture is None else ("OBS_RGB", *tick, capture, int(chroma == 420))
    camera = (0,) * 18 if capture is None else CAMERA
    fields = (*action, 3, 117, 590, 0, *camera, 0, 0, -1, *SENSORS)
    return (" ".join(map(str, fields)) + "\n").encode()


def check_joints(line, step, last):
    fields = line.split()
    require(len(fields) == 121 and fields[:3] == ["JOINTS", str(step), str(step * 10)], line[:160])
    require(int(fields[10]) == last, f"Unexpected Cognition completion: {line[:160]}")
    require(all(math.isfinite(float(v)) for v in fields[1:]) and min(map(float, fields[33:])) >= 0,
            "Invalid motor or observation data")


def verify_log(folder, chroma):
    lines = (folder / "controller.log").read_text().splitlines()

    def events(prefix):
        return [json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)]

    packed = events("MujocoK1 packed_frame ")
    require(packed == [{"capture_ms": t, "bytes": WIDTH * HEIGHT * 2, "fnv1a64": h}
                       for t, h in zip(EXPOSURES.values(), PACKED[chroma])], f"Wrong YUYV: {packed}")
    events_by_stage = events("MujocoK1 timing ")
    timing = [r for r in events_by_stage if r["stage"] == "cognition"]
    require([(r["step"], r["capture_ms"]) for r in timing] == list(EXPOSURES.items()), timing)
    first = [r for r in events_by_stage if r["stage"] == "first_motion"]
    require([(r["source_ms"], r["capture_ms"]) for r in first] ==
            [((step + 1) * 10, stamp) for step, stamp in EXPOSURES.items()], first)
    for prefix in ("", "cognition_"):
        used = [(r[prefix + "motion_sample_ms"], r[prefix + "motion_in_window"]) for r in timing]
        require(used == [(70, True), (160, False)], f"{prefix}motion history: {used}")
    candidates = [json.loads(line) for line in (folder / "candidates.jsonl").read_text().splitlines()]
    require([r["timestamp_ms"] for r in candidates] == [100001 + t for t in EXPOSURES.values()],
            "Missing or stale detector input")
    inputs = [r["input_tensor_fnv1a64"] for r in candidates]
    require(len(set(inputs)) == len(EXPOSURES), "Detector reused its input")
    joints = [line for line in (folder / "replies.txt").read_bytes().splitlines(keepends=True)
              if line.startswith(b"JOINTS ")]
    history = [{k: v for k, v in r.items() if k.endswith(("_ms", "_in_window"))} |
               {"first_motion_ms": read["source_ms"]} for r, read in zip(timing, first)]
    return {"packed": packed, "input_tensor_fnv1a64": inputs, "history": history, "joint_receipts": len(joints),
            "joints_sha256": hashlib.sha256(b"".join(joints)).hexdigest()}


def run(binary, root, folder, images, chroma, shared, busy=False):
    folder.mkdir()
    command = [binary, "--root", root, "--vision", "rgb", "--team", "117", "--opponent-team", "118",
               "--players", "1", "--player", "1", "--location", "LField", "--seed", "1729"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BH_K1_", "BHUMAN_REPLAY_"))}
    platform, key = ("macOS", "DYLD_LIBRARY_PATH") if sys.platform == "darwin" else ("Linux", "LD_LIBRARY_PATH")
    libraries = ROOT / "Util/onnxruntime/lib" / platform
    env[key] = os.pathsep.join(filter(None, (str(libraries), env.get(key))))
    env.update(HOME=str(root), TMPDIR=str(root), BH_ONNX_THREADS="1", OPENBLAS_NUM_THREADS="1",
               BH_K1_CAMERA_EVENT_READY="rgb", BH_K1_SHM_HASH="1", BH_K1_TIMING="1",
               BHUMAN_REPLAY_CANDIDATES=str(folder / "candidates.jsonl"))
    with ExitStack() as stack:
        fds = ()
        if shared:
            backing = stack.enter_context(tempfile.TemporaryFile(dir=root))
            backing.truncate(RGB_BYTES)
            fds = (backing.fileno(),)
            command.extend(["--obs-rgb-fd", str(fds[0])])
            slot = stack.enter_context(mmap.mmap(fds[0], RGB_BYTES, access=mmap.ACCESS_WRITE))
        log = stack.enter_context((folder / "controller.log").open("xb"))
        replies = stack.enter_context((folder / "replies.txt").open("xb"))
        p = stack.enter_context(subprocess.Popen(command, cwd=root, env=env, pass_fds=fds,
                                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log))
        timer = Timer(90, p.kill)
        timer.start()
        stack.callback(timer.cancel)
        stack.callback(p.kill)

        def exchange(packet=b""):
            if packet:
                p.stdin.write(packet)
                p.stdin.flush()
            line = p.stdout.readline()
            require(line.endswith(b"\n"), f"Missing reply, inspect {log.name}")
            replies.write(line)
            return line[:-1].decode("ascii")

        require(exchange() == ("READY OBS RGB SHM" if shared else "READY OBS RGB"), "Wrong handshake")
        last = -1
        for step in range(max(EXPOSURES) + 2):
            check_joints(exchange(header(step)), step, last)
            if step not in EXPOSURES:
                continue
            stamp, rgb = EXPOSURES[step], images[step]
            request = header(step, stamp, chroma)
            if shared:
                slot[:] = rgb
            else:
                request += rgb
            require(exchange(request) == f"ACCEPTED {step} {step * 10} {stamp}", "Mismatched image receipt")
            if shared:
                slot[:] = b"\xff\x00\x00" * (WIDTH * HEIGHT)  # Return ownership before DRAIN.
            if busy:
                extra, _ = p.communicate(header(step, stamp + 1, chroma))
                require(not extra and p.returncode == 1 and "observation in flight" in Path(log.name).read_text(),
                        "A second observation was not rejected while waiting for a completion receipt")
                return
            check_joints(exchange(b"DRAIN\n"), step, stamp)
            last = stamp
        p.stdin.close()
        require(not p.stdout.read() and p.wait() == 0, f"Unexpected EOF or output in {folder}")
    return verify_log(folder, chroma)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="B-Human Config directory")
    parser.add_argument("--output", type=Path, required=True, help="New report directory outside the checkout")
    args = parser.parse_args()
    binary, config, out = args.binary.resolve(strict=True), args.config.resolve(strict=True), args.output.resolve()
    if any(out.is_relative_to(p) for p in (ROOT, config)):
        parser.error("choose a new output outside the checkout and source Config")
    out.mkdir(parents=True)
    images = {step: gradient(offset) for step, offset in zip(EXPOSURES, (0, 93))}
    result = {"binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "rgb_sha256": [hashlib.sha256(rgb).hexdigest() for rgb in images.values()]}
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        root = Path(scratch)
        shutil.copytree(config, root / "Config", ignore=shutil.ignore_patterns("CoreMLCache", "TensorRTCache"))
        (root / "Config/NeuralNets/CoreMLCache").mkdir()
        for chroma in PACKED:
            pipe = run(binary, root, out / f"{chroma}-pipe", images, chroma, False)
            shm = run(binary, root, out / f"{chroma}-shm", images, chroma, True)
            require(pipe == shm, f"{chroma}: pipe and shared RGB differ in packed pixels, tensor input or joints")
            result[str(chroma)] = pipe
        run(binary, root, out / "busy", images, 420, True, busy=True)
    result["busy_rejected"] = True
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print("K1 RGB transfers, joint receipts, delayed exposure and busy rejection passed", out)


if __name__ == "__main__":
    main()
