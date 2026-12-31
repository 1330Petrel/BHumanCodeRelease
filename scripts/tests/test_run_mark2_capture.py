import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_mark2_capture as runner


class LauncherTest(unittest.TestCase):
    def test_preflight_reports_firmware_realtime_and_local_listener_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version_file = root / "version.txt"
            version_file.write_text("Version: 1.7.2.0-release-00331\n")
            config = root / "Config"
            (config / "Scenarios/Default").mkdir(parents=True)
            (config / "settings.cfg").write_text(
                "location = Default;\nscenario = Default;\n"
            )
            (config / "Scenarios/Default/x5CameraProvider.cfg").write_text(
                'ip = "127.0.0.1";\nport = 7654;\nchannel = 0;\n'
            )
            binary = root / "bhuman"
            binary.write_bytes(
                b"\x7fELF\x02\x01" + bytes(12) + b"\xb7\x00BHUMAN_MARK2_CAPTURE_DIR\0"
            )
            binary.chmod(0o700)

            def command_result(command):
                return "" if command[0] == "ss" else None

            with (
                patch.object(runner, "VERSION_FILE", version_file),
                patch.object(runner.platform, "system", return_value="Linux"),
                patch.object(runner.platform, "machine", return_value="aarch64"),
                patch.object(runner, "realtime", return_value={"available": False}),
                patch.object(
                    runner.deployment, "command_result", side_effect=command_result
                ),
            ):
                report = runner.preflight(binary, root, root / "trial")
            self.assertEqual(
                report["blockers"],
                [
                    "expected firmware 1.8.1.2, found 1.7.2.0-release-00331",
                    "there is no listener at the configured local X5 camera endpoint",
                    "candidate launch cannot obtain SCHED_FIFO 21",
                ],
            )
            self.assertEqual(report["runtime"]["camera_port"], 7654)
            self.assertEqual(len(report["candidate"]["sha256"]), 64)

    def test_realtime_requires_effective_capability_in_execed_candidate(self):
        cap = f"{runner.CAP_SYS_NICE:x}"
        inherited = f"CapEff:\t{cap}\nCapBnd:\t{cap}\nCapAmb:\t0\nNoNewPrivs:\t0\n"
        with (
            patch.object(runner.resource, "RLIMIT_RTPRIO", 14, create=True),
            patch.object(runner.resource, "getrlimit", return_value=(0, 0)),
            patch.object(runner.os, "geteuid", return_value=1000),
            patch.object(runner, "read_status", return_value=inherited),
            patch.object(
                runner.deployment, "command_result", return_value=None
            ) as getcap,
        ):
            self.assertFalse(runner.realtime(Path("/candidate"))["available"])
            getcap.return_value = "/candidate cap_sys_nice=ep"
            self.assertTrue(runner.realtime(Path("/candidate"))["available"])

    def test_run_requires_handoff_confirmation_before_foreground_exec(self):
        args = ["--binary", "/candidate", "/capture/trial"]
        output = io.StringIO()
        with (
            patch.object(runner, "preflight", side_effect=lambda *_: {"blockers": []}),
            patch.object(runner.os, "execve") as execute,
            patch.object(runner.os, "umask"),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(runner.main(["--check", *args]), 0)
            output.seek(0)
            output.truncate(0)
            self.assertEqual(runner.main(["--run", *args]), 1)
            execute.assert_not_called()
            self.assertIn(
                "--handoff-confirmed", json.loads(output.getvalue())["blockers"][0]
            )
            runner.main(["--run", "--handoff-confirmed", *args])

        binary, command, env = execute.call_args.args
        self.assertEqual(
            command, [str(binary), "-c", str(Path("/home/booster").resolve()), "-w"]
        )
        self.assertEqual(env["BHUMAN_MARK2_CAPTURE_DIR"], "/capture/trial")
        self.assertEqual(env["BHUMAN_ROBOT_NAME"], "Mark2")


if __name__ == "__main__":
    unittest.main()
