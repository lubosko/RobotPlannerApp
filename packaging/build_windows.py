"""Assemble an offline Windows payload from pinned, locally supplied vendor artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime = parser.add_mutually_exclusive_group(required=True)
    runtime.add_argument("--python-zip", type=Path)
    runtime.add_argument(
        "--python-runtime",
        type=Path,
        help="Reuse a previously verified private Python runtime without downloading packages",
    )
    parser.add_argument("--winsw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--camera-runtime", type=Path)
    parser.add_argument("--iscc", type=Path)
    parser.add_argument("--foxglove-installer", type=Path)
    parser.add_argument("--foxglove-version")
    parser.add_argument("--foxglove-sha256")
    args = parser.parse_args()
    foxglove_options = (
        args.foxglove_installer,
        args.foxglove_version,
        args.foxglove_sha256,
    )
    if any(foxglove_options) and not all(foxglove_options):
        raise SystemExit(
            "Foxglove installer, version, and SHA-256 must be supplied together"
        )
    if args.foxglove_installer:
        if args.foxglove_installer.suffix.lower() != ".exe":
            raise SystemExit("The optional Foxglove installer must be an official .exe")
        actual = hashlib.sha256(args.foxglove_installer.read_bytes()).hexdigest()
        if actual.lower() != args.foxglove_sha256.lower():
            raise SystemExit("Unexpected optional Foxglove installer checksum")
    expected = {
        args.winsw: "05b82d46ad331cc16bdc00de5c6332c1ef818df8ceefcd49c726553209b3a0da",
    }
    if args.python_zip:
        expected[args.python_zip] = "d297e5ff019966817ad8502465176139f2d3d840fa4ed84b13bed399a6ab1f15"
    for artifact, digest in expected.items():
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Unexpected vendor artifact checksum: {artifact.name}")
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Output must be a new directory")
    if not (root / "frontend/dist/index.html").is_file():
        raise SystemExit("Build the frontend first")
    output.mkdir(parents=True)
    python_dir = output / "python"
    if args.python_runtime:
        runtime_source = args.python_runtime.resolve()
        if not (runtime_source / "python.exe").is_file():
            raise SystemExit("Python runtime template must contain python.exe")
        shutil.copytree(
            runtime_source,
            python_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    else:
        with zipfile.ZipFile(args.python_zip) as archive:
            archive.extractall(python_dir)
        path_file = next(python_dir.glob("python*._pth"))
        lines = [
            line
            for line in path_file.read_text().splitlines()
            if line and not line.startswith("#")
        ]
        path_file.write_text(
            "\n".join(lines + ["Lib/site-packages", "..", "import site"]) + "\n"
        )
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--only-binary=:all:",
            "--target",
            str(python_dir / "Lib/site-packages"),
            "-r",
            str(root / "requirements-lock.txt"),
        ]
        if args.wheelhouse:
            command += ["--no-index", "--find-links", str(args.wheelhouse.resolve())]
        subprocess.run(command, check=True)
    for name in ("robot_planner", "estun_platform"):
        shutil.copytree(
            root / name,
            output / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    shutil.copytree(root / "frontend/dist", output / "frontend/dist")
    if args.camera_runtime:
        camera_runtime = args.camera_runtime.resolve()
        if not (camera_runtime / "python.exe").is_file():
            raise SystemExit("Camera runtime must contain python.exe")
        shutil.copytree(
            camera_runtime,
            output / "camera-runtime",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (output / "camera-runtime.json").write_text(
            json.dumps({"python": "camera-runtime/python.exe"}, indent=2)
        )
    if (root / "controller_programs").is_dir():
        shutil.copytree(root / "controller_programs", output / "controller_programs")
    shutil.copy2(args.winsw, output / "RobotPlanner.exe")
    shutil.copy2(root / "packaging/RobotPlanner.xml", output / "RobotPlanner.xml")
    shutil.copy2(root / "dataflow-moveall.yml", output / "dataflow-moveall.yml")
    shutil.copy2(root / "dataflow-robot-state.yml", output / "dataflow-robot-state.yml")
    shutil.copy2(root / "requirements-lock.txt", output / "requirements-lock.txt")
    if args.foxglove_installer:
        optional = output / "optional"
        optional.mkdir()
        shutil.copy2(args.foxglove_installer, optional / "FoxgloveInstaller.exe")
        (optional / "foxglove.json").write_text(
            json.dumps(
                {
                    "version": args.foxglove_version,
                    "sha256": args.foxglove_sha256.lower(),
                    "source": "user-supplied official installer",
                    "redistributed_by_public_release": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    (output / "dora.cmd").write_text(
        '@echo off\n"%~dp0python\\python.exe" -c "from dora_cli import py_main; py_main()" %*\n'
    )
    subprocess.run(
        [
            str(python_dir / "python.exe"),
            "-c",
            'import robot_planner.api, robot_planner.tray, robot_planner.mujoco_engine, cryptography, dora, dora_cli, pyarrow, foxglove, mujoco, websockets; print("Offline imports passed")',
        ],
        cwd=output,
        check=True,
    )
    if args.camera_runtime:
        subprocess.run(
            [
                str(output / "camera-runtime/python.exe"),
                "-c",
                'import cv2, pyorbbecsdk; print("Camera imports passed")',
            ],
            cwd=output,
            check=True,
        )
    manifest = {
        str(p.relative_to(output))
        .replace("\\", "/"): hashlib.sha256(p.read_bytes())
        .hexdigest()
        for p in output.rglob("*")
        if p.is_file()
    }
    (output / "manifest-sha256.json").write_text(json.dumps(manifest, indent=2))
    if args.iscc:
        subprocess.run(
            [
                str(args.iscc),
                f"/DPayloadDir={output}",
                str(root / "packaging/RobotPlanner.iss"),
            ],
            check=True,
        )
    print(f"Offline payload: {output}")


if __name__ == "__main__":
    main()
