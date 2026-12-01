"""Capture our native editor window via CLI; no mouse/keyboard automation."""

import argparse
import ctypes
import os
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

import imageio_ffmpeg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument(
        "--schematic", type=Path, default=Path("native/editor_rotors.kdl")
    )
    parser.add_argument(
        "--editor", type=Path, default=Path(".tools/editor/windows/elodin.exe")
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ELODIN_ASSETS=str(Path(".tools/editor/assets").resolve()))
    for name in [
        "ELODIN_SCREENSHOT",
        "ELODIN_SCREENSHOT_TIME",
        "ELODIN_SCREENSHOT_EXIT",
        "ELODIN_SCREENSHOT_DELAY",
    ]:
        env.pop(name, None)
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    with (
        args.output.with_suffix(".editor.log").open("w") as log,
        args.output.with_suffix(".capture.log").open("w") as capture_log,
    ):
        editor = subprocess.Popen(
            [
                str(args.editor.resolve()),
                "editor",
                str(args.db.resolve()),
                "--schematic",
                str(args.schematic.resolve()),
                "--offline",
                "--replay",
                "--addr",
                "127.0.0.1:32460",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            startupinfo=startup,
        )
        capture = None
        try:
            for _ in range(40):
                assert editor.poll() is None, "Editor exited during startup"
                handle = int(
                    subprocess.check_output(
                        [
                            "powershell.exe",
                            "-NoProfile",
                            "-Command",
                            f"(Get-Process -Id {editor.pid}).MainWindowHandle.ToInt64()",
                        ],
                        text=True,
                    ).strip()
                    or "0"
                )
                rect = wintypes.RECT()
                if handle:
                    ctypes.windll.user32.GetClientRect(
                        wintypes.HWND(handle), ctypes.byref(rect)
                    )
                if (
                    handle
                    and rect.right - rect.left >= 640
                    and rect.bottom - rect.top >= 480
                ):
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("Editor window not available")
            print("Capturing editor PID", editor.pid, "HWND", handle, flush=True)
            capture = subprocess.Popen(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-y",
                    "-hide_banner",
                    "-f",
                    "lavfi",
                    "-i",
                    f"gfxcapture=hwnd={handle}:capture_cursor=0:max_framerate=60,hwdownload,format=bgra",
                    "-t",
                    str(args.seconds),
                    "-vf",
                    "scale=1600:-2",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    str(args.output),
                ],
                stdout=capture_log,
                stderr=subprocess.STDOUT,
            )
            assert capture.wait(timeout=args.seconds + 45) == 0
        finally:
            if capture is not None and capture.poll() is None:
                capture.terminate()
                capture.wait(timeout=10)
            if editor.poll() is None:
                editor.terminate()
                editor.wait(timeout=20)
    print("Saved", args.output, args.output.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
