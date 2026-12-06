"""The Apex Studio application window: a GTK 3 and WebKitGTK view onto the local Studio server.

The window runs under the system Python, which carries PyGObject. The server runs under the project's environment.
Usage: python3 -m apex_studio.window URL
"""

from __future__ import annotations

import os
import sys
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

import gi

# WebKitGTK's DMA-BUF renderer aborts the whole process when the GPU's EGL stack cannot start, for example while
# a driver update waits for a reboot. Software compositing is plenty for Studio and works everywhere.
os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")

for namespace, version in (("Gtk", "3.0"), ("Gdk", "3.0"), ("GdkPixbuf", "2.0"), ("WebKit2", "4.1")):
    gi.require_version(namespace, version)
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk, WebKit2  # noqa: E402

TITLE = "Apex Studio"
PROGRAM = "apex-studio"
ICON = Path(__file__).resolve().parent / "web" / "assets" / "mark.svg"
BACKGROUND = "#0a0d12"
SIZE = (1440, 900)
ZOOM_STEP = 1.1
ZOOM_RANGE = (0.5, 3.0)
OFFLINE = ("<body style='margin:0;display:grid;place-items:center;height:100vh;background:{background};color:#c9d1d9;"
           "font:16px system-ui,sans-serif'><p>Apex Studio is not running.<br><small>Start it with ./apex, then press "
           "Ctrl+R.</small></p></body>")


class StudioWindow(Gtk.Window):
    def __init__(self, url: str) -> None:
        super().__init__(title=TITLE)
        self.url = url
        self.origin = urlsplit(url).netloc
        self.set_default_size(*SIZE)
        try:
            self.set_icon(GdkPixbuf.Pixbuf.new_from_file_at_size(str(ICON), 256, 256))
        except GLib.Error:
            pass
        self.view = WebKit2.WebView()
        background = Gdk.RGBA()
        background.parse(BACKGROUND)
        self.view.set_background_color(background)
        self.view.get_settings().set_enable_developer_extras(True)
        self.view.connect("notify::title", self.retitle)
        self.view.connect("decide-policy", self.decide)
        self.view.connect("load-failed", self.failed)
        self.view.connect("context-menu", lambda *_: True)
        ctrl, alt, none = Gdk.ModifierType.CONTROL_MASK, Gdk.ModifierType.MOD1_MASK, Gdk.ModifierType(0)
        self.shortcuts = {
            (ctrl, Gdk.KEY_r): self.reload, (none, Gdk.KEY_F5): self.reload,
            (ctrl, Gdk.KEY_q): self.close, (ctrl, Gdk.KEY_w): self.close,
            (none, Gdk.KEY_F11): self.toggle_fullscreen,
            (none, Gdk.KEY_F12): lambda: self.view.get_inspector().show(),
            (alt, Gdk.KEY_Left): self.view.go_back, (alt, Gdk.KEY_Right): self.view.go_forward,
            (ctrl, Gdk.KEY_0): lambda: self.view.set_zoom_level(1.0),
            **{(ctrl | extra, key): lambda: self.zoom(ZOOM_STEP) for extra in (none, Gdk.ModifierType.SHIFT_MASK)
               for key in (Gdk.KEY_plus, Gdk.KEY_equal)},
            (ctrl, Gdk.KEY_KP_Add): lambda: self.zoom(ZOOM_STEP), (ctrl, Gdk.KEY_minus): lambda: self.zoom(1 / ZOOM_STEP),
            (ctrl, Gdk.KEY_KP_Subtract): lambda: self.zoom(1 / ZOOM_STEP),
        }
        self.connect("key-press-event", self.key)
        self.connect("destroy", Gtk.main_quit)
        self.add(self.view)
        self.reload()

    def reload(self) -> None:
        self.view.load_uri(self.url)

    def zoom(self, factor: float) -> None:
        self.view.set_zoom_level(min(ZOOM_RANGE[1], max(ZOOM_RANGE[0], self.view.get_zoom_level() * factor)))

    def toggle_fullscreen(self) -> None:
        if self.get_window().get_state() & Gdk.WindowState.FULLSCREEN:
            self.unfullscreen()
        else:
            self.fullscreen()

    def retitle(self, view, _param) -> None:
        self.set_title(view.get_title() or TITLE)

    def key(self, _widget, event) -> bool:
        action = self.shortcuts.get((event.state & Gtk.accelerator_get_default_mod_mask(), event.keyval))
        if action is None:
            return False
        action()
        return True

    def decide(self, _view, decision, kind) -> bool:
        """Keep Studio pages in the window; hand every other link to the desktop's default handler."""
        if kind not in (WebKit2.PolicyDecisionType.NAVIGATION_ACTION, WebKit2.PolicyDecisionType.NEW_WINDOW_ACTION):
            return False
        uri = decision.get_navigation_action().get_request().get_uri()
        target = urlsplit(uri)
        if kind == WebKit2.PolicyDecisionType.NAVIGATION_ACTION and (target.netloc == self.origin or target.scheme in ("about", "data")):
            return False
        decision.ignore()
        Gtk.show_uri_on_window(self, uri, Gdk.CURRENT_TIME)
        return True

    def failed(self, view, _event, uri, error) -> bool:
        if error.matches(WebKit2.NetworkError.quark(), WebKit2.NetworkError.CANCELLED):
            return False
        view.load_html(OFFLINE.format(background=escape(BACKGROUND)), uri)
        return True


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python3 -m apex_studio.window URL", file=sys.stderr)
        return 2
    GLib.set_prgname(PROGRAM)
    GLib.set_application_name(TITLE)
    Gdk.set_program_class(PROGRAM)
    StudioWindow(args[0]).show_all()
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
