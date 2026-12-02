"""Tile two X11 windows side-by-side (50/50 split) by partial window-title match.
Usage: DISPLAY=:10.0 python3 tile_windows.py "Gazebo Sim" "rqt_image_view"
       (left-title) (right-title)
Uses the EWMH _NET_MOVERESIZE_WINDOW client message so the window manager
(not the raw client window) handles reparenting/decorations correctly.
"""
import sys
from Xlib import X, display, Xatom
from Xlib.protocol import event as xevent

def find_windows(d, root, name_substr):
    matches = []
    def walk(win):
        try:
            name = win.get_wm_name()
        except Exception:
            name = None
        if name and name_substr.lower() in str(name).lower():
            matches.append((win, name))
        try:
            children = win.query_tree().children
        except Exception:
            children = []
        for c in children:
            walk(c)
    walk(root)
    return matches

def move_resize(d, root, win, x, y, w, h):
    # _NET_MOVERESIZE_WINDOW: gravity | source<<12 | flags<<8, then x,y,w,h
    atom = d.intern_atom("_NET_MOVERESIZE_WINDOW")
    flags = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11)  # x,y,w,h present
    data = (flags, x, y, w, h)
    ev = xevent.ClientMessage(window=win, client_type=atom, data=(32, data))
    mask = X.SubstructureRedirectMask | X.SubstructureNotifyMask
    root.send_event(ev, event_mask=mask)
    d.flush()

def main():
    left_name, right_name = sys.argv[1], sys.argv[2]
    d = display.Display()
    root = d.screen().root
    sw, sh = d.screen().width_in_pixels, d.screen().height_in_pixels
    top = 0  # adjust if a desktop panel eats vertical space

    left_matches = find_windows(d, root, left_name)
    right_matches = find_windows(d, root, right_name)
    if not left_matches:
        print(f"no window matching '{left_name}' found"); return
    if not right_matches:
        print(f"no window matching '{right_name}' found"); return

    lw, lname = left_matches[0]
    rw, rname = right_matches[0]
    print("left ->", hex(lw.id), lname)
    print("right ->", hex(rw.id), rname)

    half = sw // 2
    move_resize(d, root, lw, 0, top, half, sh - top)
    move_resize(d, root, rw, half, top, sw - half, sh - top)
    print(f"tiled: left 0,{top} {half}x{sh-top}  right {half},{top} {sw-half}x{sh-top}")

if __name__ == "__main__":
    main()
