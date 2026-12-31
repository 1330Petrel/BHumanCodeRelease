#!/usr/bin/env python3
"""Identify the running Mark2 graph process and fingerprint its deployed inputs."""

import argparse
import datetime
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

EFFECTIVE_CONFIGS = (
    "threads.cfg",
    "logger.cfg",
    "x5CameraProvider.cfg",
    "cameraIntrinsics.cfg",
    "cameraResolution.cfg",
    "cameraCalibration.cfg",
    "robotDimensions.cfg",
    "jointCalibration.cfg",
    "imuCalibration.cfg",
    "boosterProvider.cfg",
    "motorParameters.cfg",
    "fieldDimensions.cfg",
    "ballSpecification.cfg",
    "robotBallPerceptor.cfg",
    "walkingEngine.cfg",
    "getUpEngine.cfg",
)
MODEL_CONFIGS = {
    "walkingEngine.cfg": ("Walk", "modelName|kickModel"),
    "getUpEngine.cfg": ("GetUpEngine", "policyName|policyNameFast"),
}
MAPPED_LIBRARIES = re.compile(
    r"^lib(?:onnxruntime|nvinfer|nvonnxparser|cuda|cudnn|fastcdr|fastrtps)"
)
PROCESS_ENVIRONMENT = (
    b"BHUMAN_MARK2_CAPTURE_DIR",
    b"BHUMAN_BINARY",
    b"BHUMAN_ROBOT_NAME",
)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"file changed while hashing: {path}")
    return {"sha256": digest.hexdigest(), "bytes": before.st_size}


def parent_and_start(process):
    fields = (process / "stat").read_text().rsplit(") ", 1)[1].split()
    return int(fields[1]), int(fields[19])


def graph_process(pid):
    if pid is not None:
        process = Path("/proc") / str(pid)
        with (process / "exe").open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                raise ValueError(f"PID {pid} is not an ELF process")
        return process

    candidates = {}
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        try:
            executable = (process / "exe").readlink().name.removesuffix(" (deleted)")
            if executable == "bhuman":
                candidates[int(process.name)] = parent_and_start(process)[0]
        except OSError:
            continue
    leaves = candidates.keys() - set(candidates.values())
    if len(leaves) != 1:
        raise ValueError(
            f"expected one running B-Human graph; give --pid from the service process tree (found {sorted(leaves)})"
        )
    return Path("/proc") / str(leaves.pop())


def process_environment(process):
    values = {}
    for entry in (process / "environ").read_bytes().split(b"\0"):
        name, _, value = entry.partition(b"=")
        if name in PROCESS_ENVIRONMENT:
            values[name.decode()] = os.fsdecode(value)
    return values


def settings_value(text, name):
    match = re.search(rf'(?m)^\s*{name}\s*=\s*(?:"([^"\r\n]+)"|([\w.-]+))\s*;', text)
    if not match:
        raise ValueError(f"cannot read {name} from Config/settings.cfg")
    return match.group(1) or match.group(2)


def config_paths(config, robot, location, scenario):
    # Settings::updateSearchPath and File::getFullNames, specialized for Mark2 K1.
    for name in (robot, location, scenario):
        if name in (".", "..") or not re.fullmatch(r"[\w.-]+", name):
            raise ValueError(f"invalid configuration directory component: {name!r}")
    yield config / "Robots" / robot
    for kind, selected in (("Locations", location), ("Scenarios", scenario)):
        if selected != "Default":
            yield config / kind / selected / "K1"
            yield config / kind / selected
    for kind in ("Robots", "Locations", "Scenarios"):
        yield config / kind / "Default" / "K1"
        yield config / kind / "Default"
    yield config


def command_result(command):
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def loaded_libraries(process):
    libraries = {}
    for line in (process / "maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        path = Path(fields[5].removesuffix(" (deleted)"))
        if path.as_posix() in libraries or not MAPPED_LIBRARIES.match(path.name):
            continue
        entry = {"mapped_inode": int(fields[4])}
        try:
            stat = path.stat()
            device = tuple(int(number, 16) for number in fields[3].split(":"))
            if (
                os.major(stat.st_dev),
                os.minor(stat.st_dev),
            ) == device and stat.st_ino == entry["mapped_inode"]:
                entry.update(fingerprint(path))
        except FileNotFoundError:
            pass
        libraries[path.as_posix()] = entry
    return libraries


def receipt(args):
    process = graph_process(args.pid)
    parent, start = parent_and_start(process)
    executable_path = (process / "exe").readlink().as_posix()
    executable = {"path": executable_path, **fingerprint(process / "exe")}
    cwd = (process / "cwd").readlink()
    config = cwd / "Config"
    settings_path = config / "settings.cfg"
    settings = settings_path.read_text()
    environment = process_environment(process)
    robot = environment.get("BHUMAN_ROBOT_NAME") or socket.gethostname()
    if robot != args.robot:
        raise ValueError(f"running robot is {robot!r}, expected {args.robot!r}")
    location = settings_value(settings, "location")
    scenario = settings_value(settings, "scenario")
    search_paths = list(config_paths(config, robot, location, scenario))
    effective = {}
    paths = [
        config / "NeuralNets/RobotBallPerceptor/ball_robot_544.onnx",
        config / "Robots/robots.cfg",
    ]
    for name in EFFECTIVE_CONFIGS:
        candidate = next(
            (
                directory / name
                for directory in search_paths
                if (directory / name).is_file()
            ),
            None,
        )
        effective[name] = (
            {"path": candidate.relative_to(cwd).as_posix(), **fingerprint(candidate)}
            if candidate
            else None
        )
        if candidate and name in MODEL_CONFIGS:
            folder, attributes = MODEL_CONFIGS[name]
            model_files = re.findall(
                rf'(?m)^\s*(?:{attributes})\s*=\s*"?([\w.-]+\.onnx)"?\s*;',
                candidate.read_text(),
            )
            paths.extend(
                config / "NeuralNets" / folder / model for model in model_files
            )

    artifacts = {}
    cache = config / "NeuralNets/TensorRTCache"
    for suffix in ("*.engine", "*.profile"):
        paths.extend(sorted(cache.glob(suffix)))
    for path in paths:
        if path.is_file():
            artifacts[path.relative_to(cwd).as_posix()] = fingerprint(path)

    version = Path("/opt/booster/version.txt")
    firmware_lines = version.read_text().splitlines() if version.is_file() else []
    firmware = next(
        (
            line.split(":", 1)[1].strip()
            for line in reversed(firmware_lines)
            if line.startswith("Version:")
        ),
        None,
    )
    arguments = (process / "cmdline").read_bytes().split(b"\0")
    library_hashes = loaded_libraries(process)
    status = command_result(["bhuman", "status", "--brief"])
    unit = command_result(
        [
            "systemctl",
            "--user",
            "show",
            "bhuman.service",
            "-p",
            "MainPID",
            "-p",
            "ActiveState",
            "-p",
            "SubState",
            "-p",
            "FragmentPath",
        ]
    )
    if (
        parent_and_start(process)[1] != start
        or (process / "exe").readlink().as_posix() != executable_path
    ):
        raise ValueError("B-Human changed while collecting the deployment receipt")

    return {
        "schema": 1,
        "observed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "pid": int(process.name),
        "parent_pid": parent,
        "process_start_ticks": start,
        "executable": executable,
        "working_directory": cwd.as_posix(),
        "watchdog_argument": b"-w" in arguments,
        "process_environment": environment,
        "robot": robot,
        "location": location,
        "scenario": scenario,
        "firmware": firmware,
        "bhuman_status_brief": status,
        "service": unit.splitlines() if unit else None,
        "settings": fingerprint(settings_path),
        "config_on_disk": effective,
        "artifacts_on_disk": artifacts,
        "runtime_mapped_libraries": library_hashes,
        "firmware_matches": firmware == args.expected_firmware,
        "executable_matches": executable["sha256"] == args.expected_exe_sha256
        if args.expected_exe_sha256
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pid", type=int, help="graph child PID if automatic discovery is ambiguous"
    )
    parser.add_argument("--robot", default="Mark2", help="expected B-Human robot name")
    parser.add_argument("--expected-firmware", default="1.8.1.2")
    parser.add_argument(
        "--expected-exe-sha256",
        type=str.lower,
        help="SHA-256 from the locally built deployment artifact",
    )
    args = parser.parse_args()
    if args.expected_exe_sha256 and not re.fullmatch(
        r"[0-9a-f]{64}", args.expected_exe_sha256
    ):
        parser.error("--expected-exe-sha256 must be 64 hexadecimal digits")
    try:
        output = receipt(args)
    except (OSError, ValueError) as error:
        print(f"Mark2 deployment receipt: {error}", file=sys.stderr)
        return 1
    print(json.dumps(output, indent=2, sort_keys=True))
    return (
        0
        if output["firmware_matches"] and output["executable_matches"] is not False
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
