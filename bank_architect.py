import ctypes
import os
import random
import threading
import time
import cv2
import keyboard
import numpy as np
import pyautogui

pyautogui.PAUSE = 0.01
pyautogui.FAILSAFE = True

BANK_CLOSE_TEMPLATE_PATH = os.path.join("images", "bank_close_x.png")
BANK_SCROLL_DOWN_TEMPLATE_PATH = os.path.join("images", "bank_scroll_down.png")

running = False
worker_thread = None

# Cached bank bounds: (bank_x1, bank_y1, bank_x2, bank_y2, vp_x1, vp_y1, vp_x2, vp_y2, scale)
_cached_bank_geometry = None


def match_template_multiscale(screen_gray, template_gray, scales=None, threshold=0.78):
    if scales is None:
        scales = [1.0] + [round(s, 2) for s in np.linspace(0.65, 1.75, 23) if round(s, 2) != 1.0]

    sh, sw = screen_gray.shape[:2]
    th, tw = template_gray.shape[:2]

    best_val = -1.0
    best_loc = None
    best_scale = 1.0
    best_size = (tw, th)

    for s in scales:
        rw = max(4, int(round(tw * s)))
        rh = max(4, int(round(th * s)))
        if rw >= sw or rh >= sh:
            continue

        resized = (
            template_gray
            if s == 1.0
            else cv2.resize(
                template_gray,
                (rw, rh),
                interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR,
            )
        )
        res = cv2.matchTemplate(screen_gray, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if max_val > best_val:
            best_val = max_val
            best_loc = max_loc
            best_scale = s
            best_size = (rw, rh)
            if s == 1.0 and best_val >= 0.88:
                break

    if best_val >= threshold and best_loc is not None:
        return best_val, best_loc, best_scale, best_size
    return None


def locate_bank_geometry(screen_bgr, force_rescan=False):
    """
    Find the OSRS Bank window and item viewport bounds:
      Returns (bank_x1, bank_y1, bank_x2, bank_y2, vp_x1, vp_y1, vp_x2, vp_y2, scale)
    """
    global _cached_bank_geometry
    sh, sw = screen_bgr.shape[:2]

    if _cached_bank_geometry is not None and not force_rescan:
        bx1, by1, bx2, by2, vx1, vy1, vx2, vy2, sc = _cached_bank_geometry
        if bx2 <= sw and by2 <= sh:
            return _cached_bank_geometry

    screen_gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
    close_tmpl = cv2.imread(BANK_CLOSE_TEMPLATE_PATH, 0) if os.path.exists(BANK_CLOSE_TEMPLATE_PATH) else None
    scroll_tmpl = cv2.imread(BANK_SCROLL_DOWN_TEMPLATE_PATH, 0) if os.path.exists(BANK_SCROLL_DOWN_TEMPLATE_PATH) else None

    if close_tmpl is not None:
        m_close = match_template_multiscale(screen_gray, close_tmpl, threshold=0.76)
        if m_close is not None:
            c_val, (cx, cy), scale, (cw, ch) = m_close
            # In baseline screenshot (scale=1.0):
            # close_x is at (998, 44) size 27x28
            # bank window is (308, 36, 1032, 1242)
            # item viewport is (365, 158, 995, 1180)
            bank_x1 = max(0, int(round(cx - 690 * scale)))
            bank_y1 = max(0, int(round(cy - 10 * scale)))
            bank_x2 = min(sw, int(round(cx + cw + 10 * scale)))

            vp_x1 = max(0, int(round(cx - 633 * scale)))
            vp_y1 = max(0, int(round(cy + 114 * scale)))
            vp_x2 = min(sw, int(round(cx - 3 * scale)))

            # Check scroll_down template in the vertical strip below close_x to get exact bottom of viewport
            strip_x1 = max(0, cx - int(round(20 * scale)))
            strip_x2 = min(sw, cx + cw + int(round(20 * scale)))
            strip_y1 = min(sh - 10, vp_y1 + int(round(150 * scale)))
            strip_gray = screen_gray[strip_y1:, strip_x1:strip_x2]

            vp_y2 = min(sh, int(round(cy + 1136 * scale)))
            if scroll_tmpl is not None and strip_gray.size > 0:
                m_scroll = match_template_multiscale(strip_gray, scroll_tmpl, scales=[scale, 1.0], threshold=0.75)
                if m_scroll is not None:
                    _, (sx, sy), _, (sw_t, sh_t) = m_scroll
                    abs_sy = strip_y1 + sy
                    vp_y2 = min(sh, abs_sy + sh_t)

            bank_y2 = min(sh, vp_y2 + int(round(65 * scale)))
            _cached_bank_geometry = (bank_x1, bank_y1, bank_x2, bank_y2, vp_x1, vp_y1, vp_x2, vp_y2, scale)
            print(
                f"[BankArchitect] Calibrated bank window=({bank_x1}, {bank_y1}, {bank_x2}, {bank_y2}), "
                f"viewport=({vp_x1}, {vp_y1}, {vp_x2}, {vp_y2}), scale={scale:.2f} (conf={c_val:.3f})"
            )
            return _cached_bank_geometry

    # Fallback: use full screen if close button wasn't matched
    return (0, 0, sw, sh, int(sw * 0.15), int(sh * 0.10), int(sw * 0.70), int(sh * 0.85), 1.0)


def detect_architect_overlays(screen_bgr, bank_geom=None):
    """
    Detect Bank Architect's Orange (MOVE_SOURCE: FROM / MOVE) and Blue (MOVE_TARGET: TO / DROP / TAB) overlays.
    BankGuideOverlay colors:
      - MOVE_SOURCE: RGBA(255, 205, 60, 240)  -> Orange/gold
      - MOVE_TARGET: RGBA(90, 200, 255, 240)  -> Light blue/cyan
    Each detected component is classified as:
      - 'CELL'  : A full 4px hollow border around a bank item slot or tab header (ready to drag/drop!)
      - 'BADGE' : A compact solid pill badge at the top or bottom edge of the viewport (means the slot is off-screen
                  and we need to scroll UP if at the top edge, or DOWN if at the bottom edge).
    Returns (source_info, target_info) where each is a dict or None:
      {
          'kind': 'CELL' | 'BADGE',
          'box': (x1, y1, x2, y2),
          'center': (cx, cy),
          'area': int,
          'fill_ratio': float,
      }
    """
    if bank_geom is None:
        bank_geom = locate_bank_geometry(screen_bgr)
    bx1, by1, bx2, by2, vx1, vy1, vx2, vy2, scale = bank_geom

    roi = screen_bgr[by1:by2, bx1:bx2]
    if roi.size == 0:
        return None, None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    # 1. Orange MOVE_SOURCE: RGBA(255, 205, 60, 240) blended at 94% alpha over bank background
    # Gives R in [210..255], G in [165..220], B in [35..88], (R - G) ~ 48, (R - B) >= 130
    orange_mask = (
        (r >= 210)
        & (g >= 165) & (g <= 222)
        & (b >= 32) & (b <= 90)
        & ((r - b) >= 130)
        & (np.abs((r - g) - 48) <= 28)
    ).astype(np.uint8)

    # 2. Blue MOVE_TARGET: RGBA(90, 200, 255, 240) blended at 94% alpha over bank background
    # Gives B in [200..255], G in [160..218], R in [58..115], (B - G) ~ 52, (B - R) >= 110
    blue_mask = (
        (b >= 200)
        & (g >= 160) & (g <= 218)
        & (r >= 55) & (r <= 118)
        & ((b - r) >= 110)
        & (np.abs((b - g) - 52) <= 28)
    ).astype(np.uint8)

    # Close tiny gaps (e.g. where the white arrow connector crosses the 4px cell border)
    kernel = np.ones((3, 3), dtype=np.uint8)
    orange_closed = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, kernel)
    blue_closed = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)

    min_area = max(45, int(round(70 * (scale ** 2))))
    cell_min_h = max(24, int(round(33 * scale)))
    cell_min_w = max(26, int(round(35 * scale)))

    def _extract_best(mask_closed, raw_mask):
        num, _, stats, _ = cv2.connectedComponentsWithStats(mask_closed)
        best_cell = None
        best_badge = None

        for i in range(1, num):
            x, y, w, h, _ = stats[i]
            raw_area = int(np.count_nonzero(raw_mask[y:y + h, x:x + w]))
            if raw_area < min_area or w < 18 or h < 10:
                continue

            fill_ratio = raw_area / float(max(1, w * h))
            abs_x1, abs_y1 = bx1 + x, by1 + y
            abs_x2, abs_y2 = abs_x1 + w, abs_y1 + h
            cx = (abs_x1 + abs_x2) // 2
            cy = (abs_y1 + abs_y2) // 2

            # Check the upper-middle interior of the box: a full CELL is hollow in the upper-middle
            # so you can see the item sprite, whereas an edge BADGE is solid-filled with black text.
            iy1 = y + max(4, int(h * 0.22))
            iy2 = y + max(6, int(h * 0.55))
            ix1 = x + max(5, int(w * 0.22))
            ix2 = x + max(7, int(w * 0.78))
            interior_slice = raw_mask[iy1:iy2, ix1:ix2]
            interior_fill = float(np.mean(interior_slice > 0)) if interior_slice.size > 0 else 1.0

            is_cell = (h >= cell_min_h and w >= cell_min_w and fill_ratio < 0.64 and interior_fill < 0.35)
            info = {
                "kind": "CELL" if is_cell else "BADGE",
                "box": (abs_x1, abs_y1, abs_x2, abs_y2),
                "center": (cx, cy),
                "area": raw_area,
                "fill_ratio": fill_ratio,
            }
            if is_cell:
                if best_cell is None or raw_area > best_cell["area"]:
                    best_cell = info
            else:
                if best_badge is None or raw_area > best_badge["area"]:
                    best_badge = info

        # Prefer a visible CELL over a BADGE if both somehow matched
        return best_cell if best_cell is not None else best_badge

    src_info = _extract_best(orange_closed, orange_mask)
    dst_info = _extract_best(blue_closed, blue_mask)
    return src_info, dst_info


def random_point_in_cell(box):
    """Pick a tight random point near the center of a slot/tab cell."""
    x1, y1, x2, y2 = box
    w = max(4, x2 - x1)
    h = max(4, y2 - y1)
    cx = (x1 + x2) / 2.0
    # Slight upward bias (-2px) to avoid clicking the bottom label bar if possible, still well inside the slot
    cy = (y1 + y2) / 2.0 - min(3.0, h * 0.06)
    rx = max(2, int(round(w * 0.18)))
    ry = max(2, int(round(h * 0.16)))
    px = int(round(random.uniform(cx - rx, cx + rx)))
    py = int(round(random.uniform(cy - ry, cy + ry)))
    return (px, py)


def scroll_bank_towards_badge(badge_info, bank_geom):
    """
    When a source or target item is off-screen, Bank Architect draws an edge badge at either:
      - Top of item viewport (cy near vp_y1) -> Item is ABOVE current view -> Scroll UP (+clicks)
      - Bottom of item viewport (cy near vp_y2) -> Item is BELOW current view -> Scroll DOWN (-clicks)
    """
    _, _, _, _, vx1, vy1, vx2, vy2, _ = bank_geom
    vp_mid_y = (vy1 + vy2) // 2
    _, badge_cy = badge_info["center"]

    # Move cursor inside the bank item grid so OSRS receives the mouse wheel scroll
    cur_x, cur_y = pyautogui.position()
    if not (vx1 + 25 <= cur_x <= vx2 - 25 and vy1 + 25 <= cur_y <= vy2 - 25):
        hover_x = int(round((vx1 + vx2) / 2.0 + random.uniform(-60, 60)))
        hover_y = int(round((vy1 + vy2) / 2.0 + random.uniform(-60, 60)))
        pyautogui.moveTo(hover_x, hover_y, duration=random.uniform(0.04, 0.07), _pause=False)
        time.sleep(0.02)

    scroll_up = badge_cy < vp_mid_y
    direction_str = "UP" if scroll_up else "DOWN"
    # In Windows/pyautogui, positive scroll(clicks) scrolls UP, negative scrolls DOWN
    wheel_step = 120 if scroll_up else -120

    # Perform 5 rapid scroll ticks per step so we reach off-screen items quickly without overshooting
    for _ in range(5):
        if not running:
            return
        pyautogui.scroll(wheel_step, _pause=False)
        time.sleep(random.uniform(0.015, 0.025))

    print(f"[BankArchitect] Off-screen badge at {badge_info['center']} -> scrolling {direction_str}...")
    time.sleep(random.uniform(0.06, 0.09))


def perform_drag(src_box, dst_box):
    """
    Drag smoothly from the Orange square (src_box) to the Blue square (dst_box) in OSRS Bank.
    """
    sx, sy = random_point_in_cell(src_box)
    dx, dy = random_point_in_cell(dst_box)

    # 1. Move to Orange source square
    pyautogui.moveTo(sx, sy, duration=random.uniform(0.05, 0.08), _pause=False)
    time.sleep(random.uniform(0.035, 0.055))

    # 2. Press and hold left mouse button
    pyautogui.mouseDown(button="left", _pause=False)
    time.sleep(random.uniform(0.045, 0.065))

    # 3. Drag to Blue target square (OSRS bank requires cursor to arrive before releasing)
    dist = ((dx - sx) ** 2 + (dy - sy) ** 2) ** 0.5
    drag_dur = max(0.08, min(0.18, dist / 4500.0 + random.uniform(0.06, 0.09)))
    pyautogui.moveTo(dx, dy, duration=drag_dur, tween=pyautogui.easeOutQuad, _pause=False)
    time.sleep(random.uniform(0.045, 0.065))

    # 4. Release left mouse button
    pyautogui.mouseUp(button="left", _pause=False)
    print(f"[BankArchitect] Dragged FROM {(sx, sy)} -> TO {(dx, dy)}")


def bank_architect_worker():
    """
    Main loop:
      1. Finds the Orange (FROM/MOVE) and Blue (TO/DROP) highlights on the bank screen.
      2. If both are visible CELLs, drags directly from Orange -> Blue.
      3. If Orange is an off-screen BADGE, scrolls the bank until the Orange CELL is visible.
      4. If Orange is a visible CELL and Blue is an off-screen BADGE (e.g. sorting a long tab),
         scrolls towards Blue (or if too far apart to fit in one view, holds Orange while scrolling to Blue!).
    """
    global running
    consecutive_idle = 0
    same_source_scrolls = 0
    last_scroll_dir = None

    print("[BankArchitect] Automation STARTED! Press F6 (or Esc) at any time to stop.")

    # Force a fresh bank geometry calibration on start
    shot = pyautogui.screenshot()
    screen_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    bank_geom = locate_bank_geometry(screen_bgr, force_rescan=True)

    while running:
        try:
            shot = pyautogui.screenshot()
            screen_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
            src_info, dst_info = detect_architect_overlays(screen_bgr, bank_geom)

            # Case 0: Neither visible -> wait briefly (plugin might be syncing the next move after a drag)
            if src_info is None and dst_info is None:
                consecutive_idle += 1
                if consecutive_idle >= 25:
                    print("[BankArchitect] No Orange/Blue squares detected for ~2.5s (Sorting complete or bank closed). Stopping.")
                    running = False
                    break
                time.sleep(0.10)
                continue

            consecutive_idle = 0

            # Case 1: Both Orange (source) and Blue (target) are full visible CELLs -> Drag immediately!
            if src_info is not None and src_info["kind"] == "CELL" and dst_info is not None and dst_info["kind"] == "CELL":
                same_source_scrolls = 0
                perform_drag(src_info["box"], dst_info["box"])
                # Wait 0.6~0.9s (1+ game tick) for OSRS bank & Bank Architect overlay UI to update
                time.sleep(random.uniform(0.60, 0.90))
                continue

            # Case 2: Source is an off-screen BADGE -> Scroll bank towards the source item first!
            if src_info is not None and src_info["kind"] == "BADGE":
                scroll_bank_towards_badge(src_info, bank_geom)
                continue

            # Case 3: Source is a visible CELL, but Target is an off-screen BADGE (grid move across rows)
            if src_info is not None and src_info["kind"] == "CELL" and dst_info is not None and dst_info["kind"] == "BADGE":
                _, _, _, _, vx1, vy1, vx2, vy2, _ = bank_geom
                vp_mid_y = (vy1 + vy2) // 2
                target_is_up = dst_info["center"][1] < vp_mid_y
                src_cy = src_info["center"][1]

                # Check if we can scroll slightly so BOTH source and target fit in the viewport at once:
                # If target is UP, scrolling UP moves items DOWN on screen (so source must not be near bottom vy2).
                # If target is DOWN, scrolling DOWN moves items UP on screen (so source must not be near top vy1).
                can_scroll_without_losing_src = (
                    (target_is_up and src_cy < vy2 - 140)
                    or ((not target_is_up) and src_cy > vy1 + 140)
                )

                if can_scroll_without_losing_src and same_source_scrolls < 4:
                    same_source_scrolls += 1
                    scroll_bank_towards_badge(dst_info, bank_geom)
                    continue

                # Otherwise, source and target are further apart than 1 viewport height!
                # Pick up (mouseDown) the Orange source cell, scroll while holding left-click until Blue CELL appears, then drop!
                sx, sy = random_point_in_cell(src_info["box"])
                print(f"[BankArchitect] Source and target are far apart -> holding FROM at {(sx, sy)} while scrolling to TO...")
                pyautogui.moveTo(sx, sy, duration=random.uniform(0.05, 0.08), _pause=False)
                time.sleep(random.uniform(0.04, 0.06))
                pyautogui.mouseDown(button="left", _pause=False)
                time.sleep(random.uniform(0.05, 0.08))

                try:
                    dropped = False
                    for _ in range(25):
                        if not running:
                            break
                        shot_drag = pyautogui.screenshot()
                        bgr_drag = cv2.cvtColor(np.array(shot_drag), cv2.COLOR_RGB2BGR)
                        _, dst_now = detect_architect_overlays(bgr_drag, bank_geom)
                        if dst_now is not None and dst_now["kind"] == "CELL":
                            dx, dy = random_point_in_cell(dst_now["box"])
                            pyautogui.moveTo(dx, dy, duration=random.uniform(0.08, 0.14), tween=pyautogui.easeOutQuad, _pause=False)
                            time.sleep(random.uniform(0.05, 0.07))
                            pyautogui.mouseUp(button="left", _pause=False)
                            print(f"[BankArchitect] Dropped held item onto TO at {(dx, dy)}!")
                            dropped = True
                            break
                        elif dst_now is not None and dst_now["kind"] == "BADGE":
                            scroll_bank_towards_badge(dst_now, bank_geom)
                        else:
                            time.sleep(0.06)
                    if not dropped:
                        pyautogui.mouseUp(button="left", _pause=False)
                except Exception:
                    pyautogui.mouseUp(button="left", _pause=False)

                same_source_scrolls = 0
                time.sleep(random.uniform(0.60, 0.90))
                continue

            # Case 4: Only target badge/cell is visible (e.g., source wasn't detected or is obscured)
            if src_info is None and dst_info is not None:
                if dst_info["kind"] == "BADGE":
                    scroll_bank_towards_badge(dst_info, bank_geom)
                else:
                    time.sleep(0.08)

        except pyautogui.FailSafeException:
            print("[BankArchitect] PyAutoGUI fail-safe triggered (mouse moved to screen corner). Stopping.")
            running = False
            break
        except Exception as exc:
            print(f"[BankArchitect] Error in loop: {exc}")
            time.sleep(0.15)


def toggle_bank_architect(e):
    global running, worker_thread
    if e.event_type == keyboard.KEY_DOWN:
        if not running:
            running = True
            worker_thread = threading.Thread(target=bank_architect_worker, daemon=True)
            worker_thread.start()
        else:
            running = False
            print("[BankArchitect] Stopping...")


def stop_bank_architect(e):
    global running
    if e.event_type == keyboard.KEY_DOWN and running:
        running = False
        print("[BankArchitect] Stopped via Esc.")


if __name__ == "__main__":
    keyboard.on_press_key("f6", toggle_bank_architect)
    keyboard.on_press_key("esc", stop_bank_architect)
    print(
        "====================================================================\n"
        " Bank Architect Auto-Organizer Ready!\n"
        "  - Open your OSRS Bank with Bank Architect guide active\n"
        "  - Press F6 to START / PAUSE automatic dragging & scrolling\n"
        "  - Press Esc (or move mouse to top-left corner) to STOP immediately\n"
        "===================================================================="
    )
    keyboard.wait()

