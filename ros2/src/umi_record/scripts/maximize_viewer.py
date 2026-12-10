"""在 Ubuntu 的 X11 桌面上按进程号最大化本次 Rerun 窗口。"""

import re
import subprocess
import sys
import time

import gi

gi.require_version("Gdk", "3.0")
gi.require_version("GdkX11", "3.0")
from gi.repository import Gdk, GdkX11


def maximize(pid: int) -> bool:
    """等待窗口登记，按 PID 匹配后让窗口管理器执行最大化。"""
    display = Gdk.Display.get_default()
    if display is None:
        return False
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        # Xfwm 只有一个窗口时可能不提供堆叠列表，直接查询普通客户窗口列表。
        clients = subprocess.check_output(["xprop", "-root", "_NET_CLIENT_LIST"])
        for xid in reversed(re.findall(rb"0x[0-9a-fA-F]+", clients)):
            owner = subprocess.run(
                ["xprop", "-id", xid, "_NET_WM_PID"], capture_output=True,
            )
            if owner.returncode or owner.stdout.partition(b"=")[2].strip() != str(pid).encode():
                continue
            window = GdkX11.X11Window.foreign_new_for_display(display, int(xid, 16))
            if window is not None:
                window.maximize()
                display.sync()
                return True
        time.sleep(0.2)
    return False


if __name__ == "__main__":
    sys.exit(0 if maximize(int(sys.argv[1])) else 1)
