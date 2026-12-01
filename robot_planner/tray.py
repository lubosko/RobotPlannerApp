"""Windows notification-area companion for the Robot Planner service."""

import argparse
import atexit
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import ssl
import subprocess
import socket
import threading
import urllib.error
import urllib.request
import webbrowser
from urllib.parse import quote

from PIL import Image, ImageDraw
import pystray

URL = "https://localhost:8443"
STATUS_URL = URL + "/health"
FOXGLOVE_SOCKET = f"ws://{socket.gethostname()}:8765"
FOXGLOVE_URL = (
    "foxglove://open?ds=foxglove-websocket&ds.url="
    + quote(FOXGLOVE_SOCKET, safe="")
)


def tls_context():
    """Trust the installed Robot Planner CA while retaining TLS verification."""
    program_data = Path(os.environ.get("PROGRAMDATA", Path.home()))
    certificate = program_data / "RobotPlanner" / "tls" / "robot-planner-ca.crt"
    if certificate.is_file():
        context = ssl.create_default_context(cafile=str(certificate))
        # Certificates created before 0.5.1 did not include an authority key
        # identifier. Keep signature and hostname verification, but relax only
        # OpenSSL's strict extension check for that persisted local CA.
        strict = getattr(ssl, "VERIFY_X509_STRICT", 0)
        if strict:
            context.verify_flags &= ~strict
        return context
    return ssl.create_default_context()


def service_running():
    try:
        with urllib.request.urlopen(
            STATUS_URL, timeout=1.5, context=tls_context()
        ) as response:
            payload = json.load(response)
            return (
                response.status == 200 and payload.get("application") == "Robot Planner"
            )
    except (OSError, ValueError, urllib.error.URLError):
        return False


def service_status():
    try:
        with urllib.request.urlopen(
            STATUS_URL, timeout=1.5, context=tls_context()
        ) as response:
            payload = json.load(response)
            return payload if response.status == 200 else {}
    except (OSError, ValueError, urllib.error.URLError):
        return {}


def make_icon(running):
    image = Image.new("RGBA", (64, 64), (18, 46, 55, 255))
    draw = ImageDraw.Draw(image)
    color = (72, 183, 137, 255) if running else (211, 137, 79, 255)
    draw.rounded_rectangle(
        (3, 3, 61, 61), radius=14, fill=(27, 67, 76, 255), outline=color, width=4
    )
    draw.text((13, 18), "Rp", fill=(242, 248, 246, 255), stroke_width=1)
    draw.ellipse((47, 47, 59, 59), fill=color)
    return image


def edge_path():
    candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", ""))
        / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", ""))
        / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Microsoft/Edge/Application/msedge.exe",
    ]
    return next((path for path in candidates if path.is_file()), None)


def open_browser(*_):
    webbrowser.open(URL)


def open_window(*_):
    edge = edge_path()
    if edge:
        subprocess.Popen([str(edge), f"--app={URL}", "--start-maximized"])
    else:
        open_browser()


def foxglove_desktop_installed():
    if os.name != "nt":
        return False
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CLASSES_ROOT, r"foxglove\shell\open\command"
        ):
            return True
    except OSError:
        return False


def open_foxglove(icon=None, *_):
    if not foxglove_desktop_installed():
        if icon:
            icon.notify(
                "Install Foxglove Desktop and register the foxglove:// URI handler.",
                "Foxglove Desktop is not installed",
            )
        return
    try:
        os.startfile(FOXGLOVE_URL)
    except OSError:
        if icon:
            icon.notify(
                "The foxglove:// URI handler could not be opened.",
                "Foxglove Desktop launch failed",
            )


def copy_foxglove_address(*_):
    subprocess.run(
        ["clip.exe"],
        input=FOXGLOVE_SOCKET,
        text=True,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def status_path():
    root = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "RobotPlanner"
    root.mkdir(parents=True, exist_ok=True)
    return root / "tray-status.json"


def write_status(running):
    status_path().write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "running": running,
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "url": URL,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def single_instance():
    import ctypes

    handle = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\RobotPlannerTray")
    if not handle or ctypes.windll.kernel32.GetLastError() == 183:
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
        return None
    atexit.register(ctypes.windll.kernel32.CloseHandle, handle)
    return handle


def run_tray():
    if os.name != "nt" or not single_instance():
        return
    payload = service_status()
    running = payload.get("application") == "Robot Planner"
    status = {"running": running, "foxglove": payload.get("foxglove", {})}

    def status_text(_):
        return "Service: Running" if status["running"] else "Service: Unavailable"

    def foxglove_text(_):
        return f"Foxglove Live: {status['foxglove'].get('state', 'stopped').title()}"

    icon = pystray.Icon(
        "RobotPlanner",
        make_icon(running),
        "Robot Planner — Running" if running else "Robot Planner — Unavailable",
        menu=pystray.Menu(
            pystray.MenuItem("Open in app window", open_window, default=True),
            pystray.MenuItem("Open in browser", open_browser),
            pystray.MenuItem("Open Foxglove Desktop", open_foxglove),
            pystray.MenuItem("Copy Foxglove address", copy_foxglove_address),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(status_text, None, enabled=False),
            pystray.MenuItem(foxglove_text, None, enabled=False),
            pystray.MenuItem("Exit tray icon", lambda current, _: current.stop()),
        ),
    )

    def refresh():
        unavailable_checks = 0
        while icon.visible:
            payload = service_status()
            current = payload.get("application") == "Robot Planner"
            status["foxglove"] = payload.get("foxglove", {})
            write_status(current)
            unavailable_checks = 0 if current else unavailable_checks + 1
            if current != status["running"]:
                status["running"] = current
                icon.icon = make_icon(current)
                icon.title = (
                    "Robot Planner — Running"
                    if current
                    else "Robot Planner — Unavailable"
                )
                icon.update_menu()
            elif current:
                icon.update_menu()
            if unavailable_checks >= 12:
                icon.stop()
                return
            threading.Event().wait(5)

    def setup(current):
        current.visible = True
        write_status(status["running"])
        threading.Thread(target=refresh, daemon=True).start()

    icon.run(setup=setup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--open-browser", action="store_true")
    actions.add_argument("--open-window", action="store_true")
    actions.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.open_browser:
        open_browser()
    elif args.open_window:
        open_window()
    elif args.status:
        print("running" if service_running() else "unavailable")
    else:
        run_tray()


if __name__ == "__main__":
    main()
