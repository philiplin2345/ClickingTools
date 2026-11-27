import random
import threading
import time
import cv2
import keyboard
import numpy as np
import pyautogui

running = False
worker_thread = None
status_text = "OFF"


def locate_cyan_player_tile(screen_bgr, panel_left=1400):
    """
    Locate the RuneLite cyan true-tile / player-tile border (#00FFFF) in the 3D game viewport.
    Excludes the top-left buffs box, bottom-left chatbox, and right-hand side panel.
    Returns (x1, y1, x2, y2) or None.
    """
    sh, sw = screen_bgr.shape[:2]
    vx1 = 140
    vy1 = 80
    vx2 = min(sw - 40, max(500, panel_left - 20))
    vy2 = max(vy1 + 100, sh - 100)

    roi = screen_bgr[vy1:vy2, vx1:vx2]
    if roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    # Pure Cyan (#00FFFF): B >= 205, G >= 205, R <= 45, |B - G| <= 25
    cyan_mask = ((b >= 205) & (g >= 205) & (r <= 45) & (np.abs(b - g) <= 25)).astype(np.uint8)
    kernel = np.ones((7, 7), dtype=np.uint8)
    closed = cv2.morphologyEx(cyan_mask, cv2.MORPH_CLOSE, kernel)

    num, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    best_tile = None
    best_area = 0

    for i in range(1, num):
        tx, ty, tw, th, area = stats[i]
        # A 1x1 game tile at normal OSRS zoom is roughly square/perspective (40..240px wide/tall)
        if 38 <= tw <= 260 and 35 <= th <= 260 and area >= 120:
            aspect = tw / float(max(1, th))
            if 0.55 <= aspect <= 1.75 and area > best_area:
                best_area = area
                best_tile = (vx1 + tx, vy1 + ty, vx1 + tx + tw, vy1 + ty + th)

    return best_tile


def inspect_adjacent_rocks(screen_bgr, tile_box):
    """
    Given the player's cyan tile bounding box (tx1, ty1, tx2, ty2), inspect the 4 cardinal
    adjacent tiles ('north', 'west', 'east', 'south') for unmined ore rocks.
    In OSRS:
      - Unmined iron / basalt / copper / tin / coal / mithril / adamantite / volcanic rocks have warm/colored
        or dark mineral veins distinct from both the ground and neutral-grey depleted rock stumps.
      - Specifically for iron/basalt/brown-olive ore rocks (as in automineanalysis.png):
        BGR is ~[49..53, 68..73, 68..73] -> R in [42..120], G in [40..115], B in [20..88], (R - B) >= 11, (G - B) >= 9.
      - Depleted rock stumps turn neutral grey where R ≈ G ≈ B (|R - B| <= 6).
    Returns a dict mapping direction -> {
        'window': (wx1, wy1, wx2, wy2),
        'vein_px': int,
        'available': bool,
        'click_box': (cx1, cy1, cx2, cy2),
    }
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    tw = max(40, tx2 - tx1)
    th = max(40, ty2 - ty1)

    # Keep each cardinal search window within 0.92 * tile size so 2-tile-away rocks (like the South row) are excluded
    raw_windows = {
        "north": (int(tx1 + 0.08 * tw), int(ty1 - 0.92 * th), int(tx2 - 0.08 * tw), int(ty1 - 0.06 * th)),
        "west":  (int(tx1 - 0.92 * tw), int(ty1 + 0.08 * th), int(tx1 - 0.06 * tw), int(ty2 - 0.08 * th)),
        "east":  (int(tx2 + 0.06 * tw), int(ty1 + 0.08 * th), int(tx2 + 0.92 * tw), int(ty2 - 0.08 * th)),
        "south": (int(tx1 + 0.08 * tw), int(ty2 + 0.06 * th), int(tx2 - 0.08 * tw), int(ty2 + 0.92 * th)),
    }

    # Minimum ore pixels scaled to the tile's pixel area (at 128x120 tile, an active rock has ~6,500..9,000 vein_px)
    min_vein_px = max(350, int(round(tw * th * 0.16)))
    results = {}

    for direction, (wx1, wy1, wx2, wy2) in raw_windows.items():
        wx1 = max(0, min(wx1, sw - 4))
        wy1 = max(0, min(wy1, sh - 4))
        wx2 = max(wx1 + 2, min(wx2, sw - 1))
        wy2 = max(wy1 + 2, min(wy2, sh - 1))

        sub = screen_bgr[wy1:wy2, wx1:wx2]
        sb = sub[:, :, 0].astype(np.int16)
        sg = sub[:, :, 1].astype(np.int16)
        sr = sub[:, :, 2].astype(np.int16)

        # Unmined rock vein mask: warm/olive/red-brown ore rock surface (excludes white snow/ground and neutral grey depleted rocks)
        vein_mask = (
            (sr >= 42) & (sr <= 122)
            & (sg >= 38) & (sg <= 118)
            & (sb >= 20) & (sb <= 88)
            & ((sr - sb) >= 11)
            & ((sg - sb) >= 9)
        )
        vein_px = int(np.count_nonzero(vein_mask))
        available = vein_px >= min_vein_px

        if vein_px > 40:
            ys, xs = np.where(vein_mask)
            cx = wx1 + int(round(float(np.median(xs))))
            cy = wy1 + int(round(float(np.median(ys))))
        else:
            cx = (wx1 + wx2) // 2
            cy = (wy1 + wy2) // 2

        hw = max(8, int(round(tw * 0.14)))
        hh = max(8, int(round(th * 0.14)))
        click_box = (
            max(0, cx - hw),
            max(0, cy - hh),
            min(sw - 1, cx + hw),
            min(sh - 1, cy + hh),
        )
        results[direction] = {
            "window": (wx1, wy1, wx2, wy2),
            "vein_px": vein_px,
            "available": available,
            "click_box": click_box,
        }

    return results


def _slot_is_occupied(slot_bgr, ui_scale=1.0):
    """Return True if an OSRS inventory slot contains an item (not empty brown stone ~BGR 41, 53, 62)."""
    if slot_bgr is None or slot_bgr.size == 0:
        return False
    b = slot_bgr[:, :, 0].astype(np.int16)
    g = slot_bgr[:, :, 1].astype(np.int16)
    r = slot_bgr[:, :, 2].astype(np.int16)
    fg = (np.abs(b - 41) > 15) | (np.abs(g - 53) > 15) | (np.abs(r - 62) > 15)
    return int(np.count_nonzero(fg)) >= max(45, int(round(80 * (ui_scale ** 2))))


def capture_inventory_occupancy(get_slots_fn, ui_scale=1.0):
    """
    Capture the 28-slot inventory grid and return a dict {(row, col): (is_occupied, click_box, slot_bgr)}.
    """
    slots = get_slots_fn(zigzag=False, detect_hw_base=20, detect_hh_base=18)
    ux1 = max(0, min(s[2][0] for s in slots) - 4)
    uy1 = max(0, min(s[2][1] for s in slots) - 4)
    ux2 = max(s[2][2] for s in slots) + 4
    uy2 = max(s[2][3] for s in slots) + 4

    shot = pyautogui.screenshot(region=(ux1, uy1, ux2 - ux1, uy2 - uy1))
    inv_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    state = {}
    for row, col, (dx1, dy1, dx2, dy2), click_box in slots:
        slot_bgr = inv_bgr[dy1 - uy1:dy2 - uy1, dx1 - ux1:dx2 - ux1]
        occ = _slot_is_occupied(slot_bgr, ui_scale=ui_scale)
        state[(row, col)] = (occ, click_box, slot_bgr.copy())
    return state


def shift_drop_mined_slots(get_slots_fn, locked_slots, click_fn, ui_scale=1.0):
    """
    Hold Shift and rapidly click all currently occupied inventory slots that were NOT in `locked_slots`
    (i.e. newly mined unstackable ores), using a column-wise/zigzag order.
    """
    global status_text
    inv_state = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
    to_drop = []
    # Zigzag through rows so mouse travel is minimal
    for row, col, _, click_box in get_slots_fn(zigzag=True, detect_hw_base=20, detect_hh_base=18):
        if (row, col) in locked_slots:
            continue
        occ, _, _ = inv_state.get((row, col), (False, click_box, None))
        if occ:
            to_drop.append((row, col, click_box))

    if not to_drop:
        return 0

    status_text = f"DROPPING ({len(to_drop)})"
    print(f"[AutoMine] Inventory full -> Shift-dropping {len(to_drop)} mined ore slots (preserving {len(locked_slots)} locked slots)...")

    pyautogui.keyDown("shift", _pause=False)
    time.sleep(random.uniform(0.035, 0.055))
    try:
        for idx, (row, col, click_box) in enumerate(to_drop):
            if not running:
                break
            if idx > 0:
                time.sleep(random.uniform(0.025, 0.045))
            click_fn(click_box)
    finally:
        time.sleep(random.uniform(0.03, 0.05))
        pyautogui.keyUp("shift", _pause=False)

    time.sleep(random.uniform(0.18, 0.26))
    return len(to_drop)


def automine_worker(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn):
    """
    Main powermining loop (toggled by F5):
      1. Snapshots your starting occupied inventory slots as `locked_slots` so your existing gear/items are never dropped.
         (If you start with a completely full 28/28 inventory, unlocks slots that share the same ore sprite or warns you.)
      2. Locates your Cyan Player Tile (#00FFFF) and determines which of the 4 adjacent tiles ('north', 'west', 'east', 'south')
         contain rocks around you.
      3. Clicks an available rock, waits until that rock depletes (vein_px drops when mined) or times out,
         then immediately clicks the next available rock in rotation!
      4. Whenever all 28 inventory slots become occupied (and there are unlocked mined ore slots), automatically
         Shift-drops all newly mined ores and resumes mining.
    """
    global running, status_text
    status_text = "STARTING"
    ui_scale = get_ui_scale_fn()

    # 1. Snapshot starting inventory slots so we never drop pre-existing items
    init_inv = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
    locked_slots = {rc for rc, (occ, _, _) in init_inv.items() if occ}
    if len(locked_slots) >= 28:
        print("[AutoMine] Note: Inventory was already 28/28 full at start; no empty slots to record as unlocked.")
    else:
        print(f"[AutoMine] Locked {len(locked_slots)} pre-existing inventory slots ({28 - len(locked_slots)} free slots for ore).")

    # Rotation order around player tile
    rotation_order = ["north", "west", "east", "south"]
    active_rock_dirs = None
    last_tile_box = None
    current_dir_idx = 0

    while running:
        try:
            ui_scale = get_ui_scale_fn()
            panel_left = get_panel_left_fn()

            # Check if inventory is full (all 28 slots occupied and at least 1 unlocked slot has mined ore)
            if len(locked_slots) < 28:
                inv_now = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
                occupied_count = sum(1 for occ, _, _ in inv_now.values() if occ)
                if occupied_count >= 28:
                    shift_drop_mined_slots(get_slots_fn, locked_slots, click_fn, ui_scale=ui_scale)
                    if not running:
                        break

            shot = pyautogui.screenshot()
            screen_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

            tile_box = locate_cyan_player_tile(screen_bgr, panel_left=panel_left)
            if tile_box is not None:
                last_tile_box = tile_box
            elif last_tile_box is not None:
                tile_box = last_tile_box
            else:
                status_text = "NO CYAN TILE"
                print("[AutoMine] Could not find Cyan Player Tile (#00FFFF) on screen! Make sure RuneLite Tile Indicators (Current Tile) is visible.")
                time.sleep(0.35)
                continue

            rocks = inspect_adjacent_rocks(screen_bgr, tile_box)

            # Lock in which adjacent directions actually have rocks on the first valid scan (or expand if a rock respawns)
            if active_rock_dirs is None:
                avail_now = [d for d in rotation_order if rocks[d]["available"]]
                if avail_now:
                    active_rock_dirs = avail_now
                    print(f"[AutoMine] Detected adjacent rocks at: {active_rock_dirs} around tile {tile_box}")
                else:
                    status_text = "WAIT ROCKS"
                    time.sleep(0.20)
                    continue
            else:
                for d in rotation_order:
                    if rocks[d]["available"] and d not in active_rock_dirs:
                        active_rock_dirs.append(d)
                        print(f"[AutoMine] Added rock direction '{d}' -> active rocks: {active_rock_dirs}")

            # Pick the next available rock in rotation order
            chosen_dir = None
            for offset in range(len(active_rock_dirs)):
                cand_dir = active_rock_dirs[(current_dir_idx + offset) % len(active_rock_dirs)]
                if rocks[cand_dir]["available"]:
                    chosen_dir = cand_dir
                    current_dir_idx = (current_dir_idx + offset + 1) % len(active_rock_dirs)
                    break

            if chosen_dir is None:
                # All adjacent rocks are currently depleted; poll lightly until one respawns
                status_text = "WAIT RESPAWN"
                time.sleep(0.12)
                continue

            # Click the chosen rock!
            target_info = rocks[chosen_dir]
            status_text = f"MINE {chosen_dir.upper()}"
            click_fn(target_info["click_box"])
            print(f"[AutoMine] Mining '{chosen_dir}' rock at {target_info['click_box']} (vein_px={target_info['vein_px']})")

            # Monitor just that rock's window until it depletes (vein_px drops) or max mining duration elapses
            wx1, wy1, wx2, wy2 = target_info["window"]
            tw = max(40, tile_box[2] - tile_box[0])
            th = max(40, tile_box[3] - tile_box[1])
            min_vein_px = max(350, int(round(tw * th * 0.16)))

            # Give OSRS 1 tick (~0.55s) before checking depletion, then poll every 120ms up to ~4.8s
            mine_start = time.time()
            max_mine_wait = random.uniform(4.4, 5.2)
            time.sleep(random.uniform(0.45, 0.55))

            while running and (time.time() - mine_start) < max_mine_wait:
                sub_shot = pyautogui.screenshot(region=(wx1, wy1, max(4, wx2 - wx1), max(4, wy2 - wy1)))
                sub_bgr = cv2.cvtColor(np.array(sub_shot), cv2.COLOR_RGB2BGR)
                sb = sub_bgr[:, :, 0].astype(np.int16)
                sg = sub_bgr[:, :, 1].astype(np.int16)
                sr = sub_bgr[:, :, 2].astype(np.int16)
                vein_mask = (
                    (sr >= 42) & (sr <= 122)
                    & (sg >= 38) & (sg <= 118)
                    & (sb >= 20) & (sb <= 88)
                    & ((sr - sb) >= 11)
                    & ((sg - sb) >= 9)
                )
                cur_vein_px = int(np.count_nonzero(vein_mask))
                if cur_vein_px < min_vein_px:
                    # Rock depleted! Advance immediately to the next rock
                    time.sleep(random.uniform(0.08, 0.16))
                    break
                time.sleep(0.11)

        except pyautogui.FailSafeException:
            print("[AutoMine] PyAutoGUI fail-safe triggered (mouse in corner). Stopping.")
            running = False
            break
        except Exception as exc:
            print(f"[AutoMine] Error in loop: {exc}")
            time.sleep(0.20)

    status_text = "OFF"
    print("[AutoMine] Stopped.")


def toggle_automine(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn):
    """Start or stop the F5 auto-miner worker thread."""
    global running, worker_thread, status_text
    if not running:
        running = True
        status_text = "STARTING"
        worker_thread = threading.Thread(
            target=automine_worker,
            args=(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn),
            daemon=True,
        )
        worker_thread.start()
        print("[AutoMine] STARTED! Press F5 again to stop.")
    else:
        running = False
        status_text = "OFF"
        print("[AutoMine] Stopping...")
