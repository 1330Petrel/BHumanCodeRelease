#!/usr/bin/env python3
"""Check a Mark2 capture session or run it after an on-site handoff."""

import argparse
import ipaddress
import json
import mmap
import os
import platform
import resource
import sys
from pathlib import Path

if __package__:
    from . import mark2_deployment_receipt as deployment
else:
    import mark2_deployment_receipt as deployment

VERSION_FILE = Path("/opt/booster/version.txt")
BOOSTER_PROFILE = Path("/opt/booster/BoosterRos2/fastdds_profile.xml")
TARGET_FIRMWARE = "1.8.1.2"
STARTUP_PRIORITY = 21  # Booster/Main.cpp::initInstance
CAP_SYS_NICE = 1 << 23
DEFAULT_BINARY = (
    Path(__file__).resolve().parents[1] / "Build/Linux/Booster/Develop/bhuman"
)


def read_status(path):
    try:
        return path.read_text()
    except OSError:
        return ""


def realtime(binary):
    limit = getattr(resource, "RLIMIT_RTPRIO", None)
    soft, hard = resource.getrlimit(limit) if limit is not None else (0, 0)
    status = dict(
        line.split(":", 1)
        for line in read_status(Path("/proc/self/status")).splitlines()
        if ":" in line
    )
    file_caps = deployment.command_result(["getcap", str(binary)]) or ""
    file_caps = file_caps.removeprefix(f"{binary} ")
    effective = bool(int(status.get("CapEff", "0"), 16) & CAP_SYS_NICE)
    ambient = bool(int(status.get("CapAmb", "0"), 16) & CAP_SYS_NICE)
    from_file = any(
        "cap_sys_nice" in names.split(",") and "e" in flags and "p" in flags
        for names, _, flags in (chunk.partition("=") for chunk in file_caps.split())
    )
    from_file = (
        from_file
        and status.get("NoNewPrivs", "1").strip() == "0"
        and bool(int(status.get("CapBnd", "0"), 16) & CAP_SYS_NICE)
    )
    return {
        "soft_limit": soft,
        "hard_limit": hard,
        "effective_cap_sys_nice": effective,
        "ambient_cap_sys_nice": ambient,
        "file_capabilities": file_caps or None,
        "available": soft == resource.RLIM_INFINITY
        or soft >= STARTUP_PRIORITY
        or (os.geteuid() == 0 and effective)
        or (ambient and not file_caps)
        or from_file,
    }


def inspect_configuration(config_root):
    config = config_root / "Config"
    settings = (config / "settings.cfg").read_text()
    location = deployment.settings_value(settings, "location")
    scenario = deployment.settings_value(settings, "scenario")
    paths = deployment.config_paths(config, "Mark2", location, scenario)
    camera_file = next(
        (
            path / "x5CameraProvider.cfg"
            for path in paths
            if (path / "x5CameraProvider.cfg").is_file()
        ),
        None,
    )
    if camera_file is None:
        raise ValueError("missing effective x5CameraProvider.cfg")
    camera = camera_file.read_text()
    host = ipaddress.IPv4Address(deployment.settings_value(camera, "ip"))
    port = int(deployment.settings_value(camera, "port"))
    channel = int(deployment.settings_value(camera, "channel"))
    if not 1 <= port <= 65535 or channel not in (0, 1):
        raise ValueError("invalid X5 camera port or channel")
    listener = None
    if host.is_loopback:
        sockets = deployment.command_result(["ss", "-H", "-ltn4", f"sport = :{port}"])
        if sockets is not None:
            listener = any(
                fields[3] in (f"{host}:{port}", f"0.0.0.0:{port}", f"*:{port}")
                for line in sockets.splitlines()
                if len(fields := line.split()) >= 4
            )
    return {
        "location": location,
        "scenario": scenario,
        "camera_config": str(camera_file),
        "camera_host": str(host),
        "camera_port": port,
        "camera_channel": channel,
        "local_camera_listener": listener,
    }


def preflight(binary, config_root, directory):
    blockers = []
    firmware = next(
        (
            line.split(":", 1)[1].strip()
            for line in reversed(read_status(VERSION_FILE).splitlines())
            if line.startswith("Version:")
        ),
        "",
    )
    if firmware.split("-", 1)[0] != TARGET_FIRMWARE:
        blockers.append(
            f"expected firmware {TARGET_FIRMWARE}, found {firmware or 'unknown'}"
        )
    if platform.system() != "Linux" or platform.machine() not in ("aarch64", "arm64"):
        blockers.append("the native candidate requires Linux ARM64")

    candidate = None
    try:
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError("candidate binary is missing or not executable")
        with (
            binary.open("rb") as stream,
            mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as contents,
        ):
            if contents[:6] != b"\x7fELF\x02\x01" or contents[18:20] != b"\xb7\x00":
                raise ValueError("candidate is not a little-endian ARM64 ELF")
            if contents.find(b"BHUMAN_MARK2_CAPTURE_DIR\0") < 0:
                raise ValueError("candidate lacks the native Mark2 recorder")
        candidate = deployment.fingerprint(binary)
    except (OSError, ValueError) as error:
        blockers.append(str(error))

    runtime = None
    try:
        runtime = inspect_configuration(config_root)
        if runtime["local_camera_listener"] is False:
            blockers.append(
                "there is no listener at the configured local X5 camera endpoint"
            )
    except (OSError, ValueError) as error:
        blockers.append(str(error))
    priority = realtime(binary)
    if not priority["available"]:
        blockers.append(f"candidate launch cannot obtain SCHED_FIFO {STARTUP_PRIORITY}")

    pids = deployment.command_result(["pgrep", "-x", "bhuman"])
    service_args = ["show", "bhuman.service", "-p", "ActiveState", "--value"]
    services = {
        "system": deployment.command_result(["systemctl", *service_args]),
        "user": deployment.command_result(["systemctl", "--user", *service_args]),
    }
    if pids or any(
        state in ("active", "activating", "reloading") for state in services.values()
    ):
        blockers.append("a B-Human instance already exists")
    mode = deployment.command_result(["/usr/local/sbin/bhuman-mode", "mode"])
    if mode and mode != "bhuman":
        blockers.append(f"the installed handoff tool reports mode {mode!r}")
    if os.path.lexists(directory):
        blockers.append("capture directory must be new")
    if not directory.parent.is_dir() or not os.access(
        directory.parent, os.W_OK | os.X_OK
    ):
        blockers.append("capture directory needs an existing writable parent")

    return {
        "blockers": blockers,
        "binary": str(binary),
        "candidate": candidate,
        "capture_directory": str(directory),
        "config_root": str(config_root),
        "firmware": firmware or None,
        "expected_firmware": TARGET_FIRMWARE,
        "handoff_mode": mode,
        "existing_bhuman_pids": pids.split() if pids else [],
        "bhuman_services": services,
        "realtime": priority,
        "runtime": runtime,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--check", action="store_true", help="read-only preflight (default)"
    )
    action.add_argument(
        "--run", action="store_true", help="launch the native graph in the foreground"
    )
    parser.add_argument(
        "--handoff-confirmed",
        action="store_true",
        help="on-site operator confirms robot support and the existing control/camera handoff",
    )
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--config-root", type=Path, default=Path("/home/booster"))
    parser.add_argument(
        "directory", type=Path, help="absolute path to a new capture directory"
    )
    args = parser.parse_args(argv)
    if not args.directory.is_absolute():
        parser.error("capture directory must be absolute")
    if args.handoff_confirmed and not args.run:
        parser.error("--handoff-confirmed requires --run")

    binary = args.binary.resolve()
    config_root = args.config_root.resolve()
    report = preflight(binary, config_root, args.directory)
    if args.run and not args.handoff_confirmed:
        report["blockers"].append(
            "--run requires the on-site operator's --handoff-confirmed"
        )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["blockers"]:
        return 1
    if not args.run:
        return 0

    env = os.environ.copy()
    env.update(
        BHUMAN_MARK2_CAPTURE_DIR=str(args.directory),
        BHUMAN_ROBOT_NAME="Mark2",
    )
    if BOOSTER_PROFILE.is_file():
        env.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE", str(BOOSTER_PROFILE))
    os.umask(0o077)
    os.execve(binary, [str(binary), "-c", str(config_root), "-w"], env)


if __name__ == "__main__":
    sys.exit(main())
