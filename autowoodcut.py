import os
import random
import threading
import time
import cv2
import numpy as np
import pyautogui
import automine

running = False
worker_thread = None
status_text = "OFF"

TINDERBOX_TEMPLATE_PATH = os.path.join("images", "tinderbox.png")
LOGS_TEMPLATE_PATH = os.path.join("images", "logs.png")

_template_cache = {}


def _load_rgba_template(path, ui_scale=1.0):
    """
    Load an RGBA sprite template (BGR + alpha interior/outline mask) and resize to `ui_scale`.
    Returns (tmpl_bgr, mask_u8) or (None, None).
    """
    scale_key = round(float(ui_scale), 2)
    cache_key = (path, scale_key)
    if cache_key in _template_cache:
        return _template_cache[cache_key]

    if not os.path.exists(path):
        return None, None

    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None or raw.size == 0:
        return None, None

    if raw.ndim == 3 and raw.shape[2] == 4:
        bgr = raw[:, :, :3]
        mask = (raw[:, :, 3] > 127).astype(np.uint8) * 255
    else:
        bgr = raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        mask = np.full(bgr.shape[:2], 255, dtype=np.uint8)

    if scale_key != 1.0:
        th, tw = bgr.shape[:2]
        rw = max(6, int(round(tw * scale_key)))
        rh = max(6, int(round(th * scale_key)))
        interp = cv2.INTER_AREA if scale_key < 1.0 else cv2.INTER_LINEAR
        bgr = cv2.resize(bgr, (rw, rh), interpolation=interp)
        mask = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_NEAREST)

    _template_cache[cache_key] = (bgr, mask)
    return bgr, mask


def slot_is_occupied(slot_bgr, ui_scale=1.0):
    """
    Return True if an OSRS inventory slot contains an item.
    Works reliably on BOTH transparent side panels (where empty slots show grass/walls behind them)
    AND classic opaque dark-brown stone inventory panels.

    Every OSRS item sprite has a crisp 1px pure-black silhouette border (B,G,R < 25) and strong internal edges,
    whereas empty slots (transparent or opaque) have 0 pure-black outline pixels.
    """
    if slot_bgr is None or slot_bgr.size == 0:
        return False

    b = slot_bgr[:, :, 0].astype(np.int16)
    g = slot_bgr[:, :, 1].astype(np.int16)
    r = slot_bgr[:, :, 2].astype(np.int16)

    scale_sq = max(0.45, float(ui_scale) ** 2)

    # 1. Pure-black OSRS 1px item outline + edge energy (works on BOTH transparent and opaque panels!)
    dark25 = int(np.count_nonzero((b < 25) & (g < 25) & (r < 25)))
    if dark25 >= max(12, int(round(18 * scale_sq))):
        edges = cv2.Canny(cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY), 50, 150)
        edge_px = int(np.count_nonzero(edges))
        if edge_px >= max(65, int(round(105 * scale_sq))):
            return True

    # 2. Fallback for opaque brown-stone inventory (~BGR 41, 53, 62) in case of a very bright/borderless icon
    med_b = float(np.median(b))
    med_g = float(np.median(g))
    med_r = float(np.median(r))
    if abs(med_b - 41) <= 12 and abs(med_g - 53) <= 12 and abs(med_r - 62) <= 12:
        fg = (np.abs(b - 41) > 15) | (np.abs(g - 53) > 15) | (np.abs(r - 62) > 15)
        return int(np.count_nonzero(fg)) >= max(45, int(round(80 * scale_sq)))

    return False


def match_masked_template_in_slot(slot_bgr, tmpl_bgr, mask, threshold=0.72):
    """
    Match an opaque-interior masked OSRS item template inside an inventory slot patch.
    Immune to transparent inventory background variations.
    Returns float confidence score (or -1.0 if sizes incompatible).
    """
    if slot_bgr is None or tmpl_bgr is None or mask is None:
        return -1.0
    sh, sw = slot_bgr.shape[:2]
    th, tw = tmpl_bgr.shape[:2]
    if sh < th or sw < tw:
        # Pad slot slightly if needed so template always fits
        pad_y = max(0, (th - sh + 1) // 2 + 1)
        pad_x = max(0, (tw - sw + 1) // 2 + 1)
        slot_bgr = cv2.copyMakeBorder(slot_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(slot_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED, mask=mask)
    max_val = float(res.max())
    if not np.isfinite(max_val):
        return -1.0
    return max_val


def capture_inventory_state(get_slots_fn, ui_scale=1.0, screen_bgr=None):
    """
    Capture the 28-slot inventory grid (either from a provided full `screen_bgr` or a fresh
    single region screenshot) and return a dict:
      {(row, col): {"occupied": bool, "click_box": (x1,y1,x2,y2), "detect_box": (x1,y1,x2,y2), "bgr": ndarray}}
    """
    # Use 26x24 base half-size so 46x42 RGBA templates always fit cleanly inside each slot crop
    slots = get_slots_fn(zigzag=False, detect_hw_base=26, detect_hh_base=24)
    ux1 = max(0, min(s[2][0] for s in slots) - 2)
    uy1 = max(0, min(s[2][1] for s in slots) - 2)
    ux2 = max(s[2][2] for s in slots) + 2
    uy2 = max(s[2][3] for s in slots) + 2

    if screen_bgr is not None:
        sh, sw = screen_bgr.shape[:2]
        ux2_c = min(sw, ux2)
        uy2_c = min(sh, uy2)
        inv_bgr = screen_bgr[uy1:uy2_c, ux1:ux2_c]
    else:
        shot = pyautogui.screenshot(region=(ux1, uy1, ux2 - ux1, uy2 - uy1))
        inv_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    # Inner crop margin for occupancy check (20x18 base half-size so adjacent slot edges never bleed in)
    inner_hw = max(10, int(round(20 * ui_scale)))
    inner_hh = max(9, int(round(18 * ui_scale)))

    state = {}
    ih, iw = inv_bgr.shape[:2]
    for row, col, detect_box, click_box in slots:
        dx1, dy1, dx2, dy2 = detect_box
        rx1 = max(0, dx1 - ux1)
        ry1 = max(0, dy1 - uy1)
        rx2 = min(iw, dx2 - ux1)
        ry2 = min(ih, dy2 - uy1)
        slot_bgr = inv_bgr[ry1:ry2, rx1:rx2]

        # Center inner crop for occupancy check
        scx = (rx1 + rx2) // 2
        scy = (ry1 + ry2) // 2
        ix1 = max(0, scx - inner_hw)
        iy1 = max(0, scy - inner_hh)
        ix2 = min(iw, scx + inner_hw)
        iy2 = min(ih, scy + inner_hh)
        inner_bgr = inv_bgr[iy1:iy2, ix1:ix2]

        occ = slot_is_occupied(inner_bgr, ui_scale=ui_scale)
        state[(row, col)] = {
            "occupied": occ,
            "click_box": click_box,
            "detect_box": detect_box,
            "bgr": slot_bgr.copy(),
        }
    return state


def find_tinderbox_slot(inv_state, ui_scale=1.0, threshold=0.72):
    """
    Find the inventory slot containing the Tinderbox via masked RGBA template matching.
    Returns ((row, col), click_box, score) or None.
    """
    tb_bgr, tb_mask = _load_rgba_template(TINDERBOX_TEMPLATE_PATH, ui_scale=ui_scale)
    if tb_bgr is None:
        return None

    best = None
    best_score = threshold
    for rc, info in inv_state.items():
        if not info["occupied"]:
            continue
        score = match_masked_template_in_slot(info["bgr"], tb_bgr, tb_mask, threshold=threshold)
        if score >= best_score:
            best_score = score
            best = (rc, info["click_box"], score)
    return best


def is_logs_slot(slot_bgr, ui_scale=1.0, threshold=0.72):
    """
    Return True if `slot_bgr` matches the OSRS Logs sprite (normal logs via masked template match).
    Note: Oak/Willow/Maple/Yew/etc. newly chopped during the session are also tracked automatically
    because they appear in slots that were empty when woodcutting started.
    """
    lg_bgr, lg_mask = _load_rgba_template(LOGS_TEMPLATE_PATH, ui_scale=ui_scale)
    if lg_bgr is None:
        return False
    score = match_masked_template_in_slot(slot_bgr, lg_bgr, lg_mask, threshold=threshold)
    return score >= threshold


def _check_single_slot_occupied(detect_box, ui_scale=1.0):
    """Fast single-slot screenshot check used while polling a log slot during firemaking."""
    dx1, dy1, dx2, dy2 = detect_box
    cx = (dx1 + dx2) // 2
    cy = (dy1 + dy2) // 2
    hw = max(10, int(round(20 * ui_scale)))
    hh = max(9, int(round(18 * ui_scale)))
    shot = pyautogui.screenshot(region=(max(0, cx - hw), max(0, cy - hh), hw * 2, hh * 2))
    bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return slot_is_occupied(bgr, ui_scale=ui_scale)


def _build_viewport_ui_mask(sh, sw, panel_left, tile_box=None):
    """Return a uint8 mask (255 = valid 3D game viewport, 0 = UI/player excluded)."""
    mask = np.full((sh, sw), 255, dtype=np.uint8)
    # Right side panel / minimap / world hopper
    right_cut = max(400, min(sw, int(panel_left)))
    mask[:, right_cut:] = 0
    # Bottom-left chatbox
    chat_top = int(round(sh * 0.76))
    chat_right = int(round(sw * 0.37))
    mask[chat_top:, :chat_right] = 0
    # Top-left status icons / hover text strip
    mask[:95, :160] = 0
    # Screen edge margins so we don't click half-off-screen trees
    mask[:24, :] = 0
    mask[sh - 24:, :] = 0
    mask[:, :24] = 0
    # Player tile itself (+ small padding)
    if tile_box is not None:
        tx1, ty1, tx2, ty2 = tile_box
        pad = 12
        mask[max(0, ty1 - pad):min(sh, ty2 + pad), max(0, tx1 - pad):min(sw, tx2 + pad)] = 0
    return mask


def detect_standing_trees(screen_bgr, tile_box, panel_left=1400, blacklist=None):
    """
    Detect standing leafy green trees (Normal, Oak, Willow, Yew, etc.) in the 3D game viewport
    using a shadow-filtered HSV dark-canopy mask + distance-transform peak splitting.

    Why this works cleanly without RuneLite Object Markers:
      - Standing tree canopies are deep leafy green (H 22..48, S >= 70, V 12..72) with strong
        leaf texture (V_std >= 5.5) and dark shadowed foliage core (frac(V<=55) >= 0.25).
      - Tree shadows on grass are smooth and lighter (V ~ 71..82, V_std ~ 1.7..3.1, dark_frac = 0.0)
        and are 100% rejected.
      - Tree stumps are warm brown-orange (H ~ 20, V ~ 125) and never enter the mask.
      - Tiny bushes fail the canopy radius check (min_radius = 0.42 * min(tile_w, tile_h)).
      - Distance-transform local maxima split overlapping multi-tree clusters into individual trees
        so clicks always land squarely on a single tree canopy/trunk.

    Returns a list of dicts sorted by `dist_tiles` ascending:
      {
        "center": (cx, cy),
        "click_pos": (cx, click_y),
        "click_box": (x1, y1, x2, y2),
        "radius": float,
        "dist_tiles": float,
      }
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) / 2.0
    pcy = (ty1 + ty2) / 2.0
    tw = max(40, tx2 - tx1)
    th = max(40, ty2 - ty1)

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    canopy_mask = ((H >= 22) & (H <= 48) & (S >= 70) & (V >= 12) & (V <= 72)).astype(np.uint8) * 255
    vp_mask = _build_viewport_ui_mask(sh, sw, panel_left, tile_box=tile_box)
    canopy_mask = cv2.bitwise_and(canopy_mask, vp_mask)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    clean = cv2.morphologyEx(canopy_mask, cv2.MORPH_OPEN, k_open)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)

    dist_tf = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist_tf, (15, 15), 0)

    # Exclude small decorative bushes (radius ~25px at 77x61 tile) while keeping full trees (radius ~30..55px)
    min_radius = max(24.0, 0.43 * min(tw, th))
    dil_k = max(31, int(round(min(tw, th) * 0.92)) | 1)
    dilated = cv2.dilate(dist_smooth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))

    peaks_mask = (dist_smooth >= min_radius) & (dist_smooth == dilated)
    num, _, _, centroids = cv2.connectedComponentsWithStats(peaks_mask.astype(np.uint8))

    now = time.time()
    active_blacklist = [
        (bx, by) for (bx, by, exp) in (blacklist or []) if exp > now
    ]
    bl_radius_px = max(35.0, 0.75 * min(tw, th))

    trees = []
    for i in range(1, num):
        cx = int(round(centroids[i][0]))
        cy = int(round(centroids[i][1]))
        if cx < 35 or cy < 35 or cx > panel_left - 25 or cy > sh - 35:
            continue

        rad = float(dist_tf[cy, cx])
        rchk = max(12, int(round(rad * 0.55)))
        patch_v = V[max(0, cy - rchk):min(sh, cy + rchk), max(0, cx - rchk):min(sw, cx + rchk)].astype(np.float32)
        if patch_v.size == 0:
            continue

        v_std = float(patch_v.std())
        dark_frac = float(np.mean(patch_v <= 55))
        # Reject smooth grass shadows (v_std ~ 1.7-3.1, dark_frac = 0.0)
        if v_std < 5.5 or dark_frac < 0.25:
            continue

        # Skip temporarily blacklisted (unreachable) screen locations
        if any(np.hypot(cx - bx, cy - by) < bl_radius_px for bx, by in active_blacklist):
            continue

        # Aim slightly below canopy center (+15% radius) so click hits thick foliage / upper trunk reliably
        click_y = min(sh - 30, int(round(cy + 0.15 * rad)))
        hw = max(8, int(round(rad * 0.28)))
        hh = max(8, int(round(rad * 0.28)))
        click_box = (
            max(0, cx - hw),
            max(0, click_y - hh),
            min(sw - 1, cx + hw),
            min(sh - 1, click_y + hh),
        )
        dist_tiles = float(np.hypot((cx - pcx) / tw, (cy - pcy) / th))
        trees.append(
            {
                "center": (cx, cy),
                "click_pos": (cx, click_y),
                "click_box": click_box,
                "radius": rad,
                "dist_tiles": dist_tiles,
            }
        )

    trees.sort(key=lambda t: t["dist_tiles"])
    return trees


def _tile_has_active_fire(screen_bgr, tile_box):
    """Return True if bright orange/yellow fire flames are visible inside the player's current tile."""
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    sub = screen_bgr[max(0, ty1):min(sh, ty2), max(0, tx1):min(sw, tx2)]
    if sub.size == 0:
        return False
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    flame = (H >= 4) & (H <= 30) & (S >= 155) & (V >= 175)
    return int(np.count_nonzero(flame)) >= 35


def find_open_grass_tile(screen_bgr, tile_box, panel_left=1400, prefer_east=False):
    """
    Find a clear, walkable open grass tile ~1.5..3.5 tiles away from the player's cyan tile.
    Used during firemaking if a tile is blocked ('You can't light a fire here.' / existing fire / tree),
    or after a long westward fire line to walk back East into the tree clearing.
    Returns click_box (x1, y1, x2, y2) or None.
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) / 2.0
    pcy = (ty1 + ty2) / 2.0
    tw = max(40, tx2 - tx1)
    th = max(40, ty2 - ty1)

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    vp_mask = _build_viewport_ui_mask(sh, sw, panel_left, tile_box=tile_box)

    # Clear open grass (no dark tree canopy, no grey stone wall, no bright orange fire, no brown stump)
    open_grass = (
        (H >= 30) & (H <= 48)
        & (S >= 75) & (S <= 155)
        & (V >= 82) & (V <= 140)
    ).astype(np.uint8)
    open_grass = cv2.bitwise_and(open_grass, (vp_mask > 0).astype(np.uint8))

    # Candidate relative tile offsets (dx, dy)
    if prefer_east:
        offsets = [
            (3.0, 0.0), (2.5, -1.0), (2.5, 1.0), (2.0, 0.0),
            (3.5, -1.0), (3.5, 1.0), (1.5, -1.5), (1.5, 1.5),
        ]
    else:
        # Prefer shifting 1.5-2.5 tiles North/South (starts a fresh parallel fire line!) or East
        offsets = [
            (0.0, -1.8), (0.0, 1.8), (1.8, -1.2), (1.8, 1.2),
            (2.2, 0.0), (-1.8, -1.5), (-1.8, 1.5), (0.0, -2.8), (0.0, 2.8),
        ]
        random.shuffle(offsets[:4])

    half_w = max(16, int(round(tw * 0.36)))
    half_h = max(14, int(round(th * 0.36)))

    best_box = None
    best_frac = 0.62  # Require at least 62% clean open grass in the target tile patch

    for dx, dy in offsets:
        cx = int(round(pcx + dx * tw))
        cy = int(round(pcy + dy * th))
        x1 = cx - half_w
        y1 = cy - half_h
        x2 = cx + half_w
        y2 = cy + half_h
        if x1 < 35 or y1 < 35 or x2 > panel_left - 25 or y2 > sh - 35:
            continue
        if vp_mask[cy, cx] == 0:
            continue
        patch = open_grass[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        frac = float(np.mean(patch > 0))
        if frac > best_frac:
            best_frac = frac
            ch = max(8, int(round(tw * 0.14)))
            cv_h = max(8, int(round(th * 0.14)))
            best_box = (
                max(0, cx - ch),
                max(0, cy - cv_h),
                min(sw - 1, cx + ch),
                min(sh - 1, cy + cv_h),
            )
            if frac >= 0.90:
                break

    return best_box


def _get_player_tile_with_fallback(screen_bgr, panel_left, last_tile_box):
    """Locate player cyan tile, falling back to last known tile or viewport center. Returns (tile_box, is_fresh)."""
    tile = automine.locate_cyan_player_tile(screen_bgr, panel_left=panel_left)
    if tile is not None:
        return tile, True
    if last_tile_box is not None:
        return last_tile_box, False
    sh, _ = screen_bgr.shape[:2]
    cx = max(200, panel_left // 2)
    cy = sh // 2
    return (cx - 38, cy - 30, cx + 38, cy + 30), False


def burn_inventory_logs(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn, locked_slots, last_tile_box):
    """
    Firemaking phase:
      1. Locates Tinderbox dynamically in inventory via masked RGBA template matching.
      2. Collects all burnable log slots (every occupied slot not in `locked_slots` and not the tinderbox).
      3. For each log slot:
         - Clicks Tinderbox -> clicks Log slot.
         - Polls that exact log slot until it turns empty (adapts automatically to any Firemaking level!).
         - If the log doesn't burn within timeout (blocked tile / existing fire / level-up dialogue),
           steps to a clear nearby open grass tile and retries!
      Returns (fires_lit, updated_last_tile_box).
    """
    global status_text
    ui_scale = get_ui_scale_fn()
    panel_left = get_panel_left_fn()

    inv_state = capture_inventory_state(get_slots_fn, ui_scale=ui_scale)
    tb_match = find_tinderbox_slot(inv_state, ui_scale=ui_scale)
    if tb_match is None:
        status_text = "NO TINDERBOX!"
        print("[AutoWoodcut] Inventory full, but could not find Tinderbox in inventory! Make sure a Tinderbox is visible.")
        return 0, last_tile_box

    tb_rc, tb_click_box, tb_score = tb_match
    print(f"[AutoWoodcut] Starting Firemaking! Tinderbox at slot {tb_rc} (conf={tb_score:.3f})")

    # Build ordered list of burnable log slots (zigzag order for smooth mouse movement)
    ordered_slots = get_slots_fn(zigzag=True, detect_hw_base=26, detect_hh_base=24)
    log_slots = []
    for row, col, detect_box, click_box in ordered_slots:
        rc = (row, col)
        if rc == tb_rc or rc in locked_slots:
            continue
        info = inv_state.get(rc)
        if info and info["occupied"]:
            log_slots.append((rc, detect_box, click_box))

    if not log_slots:
        print("[AutoWoodcut] No unlocked log slots found to burn.")
        return 0, last_tile_box

    fires_lit = 0
    consecutive_fails = 0
    total_logs = len(log_slots)

    for idx, (rc, detect_box, log_click_box) in enumerate(log_slots):
        if not running:
            break

        # Skip if already burned
        if not _check_single_slot_occupied(detect_box, ui_scale=ui_scale):
            continue

        status_text = f"FIRE {fires_lit + 1}/{total_logs}"
        burned = False

        for attempt in range(3):
            if not running:
                break

            # On retry (or if standing directly on an active flame), step to a clear open grass tile first
            if attempt > 0:
                status_text = "MOVE CLEAR TILE"
                shot = pyautogui.screenshot()
                scr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
                tile_box, found_fresh = _get_player_tile_with_fallback(scr, panel_left, last_tile_box)
                if found_fresh:
                    last_tile_box = tile_box
                grass_box = find_open_grass_tile(scr, tile_box, panel_left=panel_left, prefer_east=False)
                if grass_box is not None:
                    print(f"[AutoWoodcut] Tile blocked or interrupted on {rc} (attempt {attempt}) -> stepping to open grass {grass_box}")
                    click_fn(grass_box)
                    time.sleep(random.uniform(0.95, 1.25))
                else:
                    time.sleep(random.uniform(0.35, 0.55))
            else:
                # Quick check if we're currently standing on top of an active fire
                if fires_lit == 0:
                    shot = pyautogui.screenshot()
                    scr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
                    tile_box, found_fresh = _get_player_tile_with_fallback(scr, panel_left, last_tile_box)
                    if found_fresh:
                        last_tile_box = tile_box
                    if _tile_has_active_fire(scr, tile_box):
                        grass_box = find_open_grass_tile(scr, tile_box, panel_left=panel_left, prefer_east=False)
                        if grass_box is not None:
                            click_fn(grass_box)
                            time.sleep(random.uniform(0.95, 1.20))

            # Click Tinderbox -> Click Log
            status_text = f"FIRE {fires_lit + 1}/{total_logs}"
            click_fn(tb_click_box)
            time.sleep(random.uniform(0.09, 0.16))
            if not running:
                break
            click_fn(log_click_box)

            # Poll just this log slot until it becomes empty (fire successfully lit!)
            burn_start = time.time()
            # Level 1-20 Firemaking can occasionally take 5-7s to catch; 7.4s avoids premature interrupts
            max_burn_wait = random.uniform(7.0, 7.8)
            time.sleep(random.uniform(0.55, 0.70))

            while running and (time.time() - burn_start) < max_burn_wait:
                if not _check_single_slot_occupied(detect_box, ui_scale=ui_scale):
                    burned = True
                    fires_lit += 1
                    consecutive_fails = 0
                    # Brief pause so character finishes stepping 1 tile West onto the next tile
                    time.sleep(random.uniform(0.22, 0.34))
                    break
                time.sleep(0.12)

            if burned:
                break

        if not burned and running:
            consecutive_fails += 1
            print(f"[AutoWoodcut] Could not burn log in slot {rc} after 3 attempts (consecutive_fails={consecutive_fails}).")
            if consecutive_fails >= 3:
                print("[AutoWoodcut] Too many consecutive firemaking failures; pausing firemaking phase.")
                break

    print(f"[AutoWoodcut] Firemaking phase finished! Lit {fires_lit}/{total_logs} fires.")
    time.sleep(random.uniform(0.30, 0.45))
    return fires_lit, last_tile_box


def autowoodcut_worker(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn):
    """
    Main Woodcutting + Firemaking loop (toggled by F4):
      1. Scans starting inventory:
         - Locates the Tinderbox (`images/tinderbox.png`) and locks it.
         - Locks all other starting non-log items (axes, gear, etc.) so they are never burned.
         - Leaves empty slots AND any pre-existing logs (`images/logs.png`) unlocked so they WILL be burned!
      2. Chops nearest standing leafy tree around the player's Cyan Tile (#00FFFF):
         - Monitors inventory occupancy + adjacent tree canopy disappearance so both 1-log trees
           (Regular) and multi-log trees (Oak/Willow/Yew) are chopped smoothly without wasted idle time.
      3. Whenever inventory reaches 28/28 full, automatically switches to Firemaking Phase:
         - Uses Tinderbox on every log in inventory, moving to clear open grass tiles whenever blocked.
      4. When all logs are burned, seamlessly resumes chopping nearby trees!
    """
    global running, status_text
    status_text = "STARTING"
    ui_scale = get_ui_scale_fn()

    # 1. Snapshot starting inventory: lock axes/tinderbox/other gear, keep empty slots & pre-existing logs unlocked
    init_inv = capture_inventory_state(get_slots_fn, ui_scale=ui_scale)
    tb_match = find_tinderbox_slot(init_inv, ui_scale=ui_scale)
    tb_rc = tb_match[0] if tb_match is not None else None

    locked_slots = set()
    preexisting_logs = 0
    for rc, info in init_inv.items():
        if not info["occupied"]:
            continue
        if rc == tb_rc:
            locked_slots.add(rc)
        elif is_logs_slot(info["bgr"], ui_scale=ui_scale):
            preexisting_logs += 1
        else:
            locked_slots.add(rc)

    if tb_rc is not None:
        print(
            f"[AutoWoodcut] Tinderbox detected at {tb_rc}. Locked {len(locked_slots)} gear/tool slots "
            f"(pre-existing logs={preexisting_logs}, burnable capacity={28 - len(locked_slots)})."
        )
    else:
        print(
            f"[AutoWoodcut] Warning: Tinderbox not detected at startup! Locked {len(locked_slots)} slots. "
            "Put a Tinderbox in your inventory before it fills up."
        )

    last_tile_box = None
    blacklist = []  # List of (x, y, expire_time) for unreachable trees
    just_finished_firemaking = False

    while running:
        try:
            ui_scale = get_ui_scale_fn()
            panel_left = get_panel_left_fn()

            # Check inventory fullness first
            inv_now = capture_inventory_state(get_slots_fn, ui_scale=ui_scale)
            occupied_count = sum(1 for info in inv_now.values() if info["occupied"])

            if occupied_count >= 28 and len(locked_slots) < 28:
                fires_lit, last_tile_box = burn_inventory_logs(
                    get_slots_fn=get_slots_fn,
                    click_fn=click_fn,
                    get_panel_left_fn=get_panel_left_fn,
                    get_ui_scale_fn=get_ui_scale_fn,
                    locked_slots=locked_slots,
                    last_tile_box=last_tile_box,
                )
                just_finished_firemaking = fires_lit > 0
                if not running:
                    break
                continue

            # Capture full screen to locate player cyan tile & nearby standing trees
            shot = pyautogui.screenshot()
            screen_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

            tile_box, found_fresh = _get_player_tile_with_fallback(screen_bgr, panel_left, last_tile_box)
            if found_fresh:
                last_tile_box = tile_box

            trees = detect_standing_trees(screen_bgr, tile_box, panel_left=panel_left, blacklist=blacklist)

            if not trees:
                # If we just walked West in a long fire line and no trees are visible, step East back toward trees
                if just_finished_firemaking:
                    grass_east = find_open_grass_tile(screen_bgr, tile_box, panel_left=panel_left, prefer_east=True)
                    if grass_east is not None:
                        status_text = "WALK TO TREES"
                        print("[AutoWoodcut] No trees in view after firemaking -> walking East back to trees.")
                        click_fn(grass_east)
                        just_finished_firemaking = False
                        time.sleep(random.uniform(1.4, 1.9))
                        continue

                status_text = "WAIT TREES"
                time.sleep(0.35)
                continue

            just_finished_firemaking = False

            # Pick the nearest standing tree
            target = trees[0]
            tx, ty = target["center"]
            status_text = f"CHOP ({occupied_count}/28)"
            click_fn(target["click_box"])
            print(
                f"[AutoWoodcut] Chopping nearest tree at ({tx},{ty}) "
                f"dist={target['dist_tiles']:.1f}t rad={target['radius']:.0f} (inv={occupied_count}/28)"
            )

            # Wait while walking to & chopping this tree
            chop_start = time.time()
            last_progress_time = chop_start
            gained_any_log = False
            last_occ = occupied_count

            # Allow extra walk time for farther trees (~0.45s/tile + 4.5s chop window)
            initial_timeout = min(10.0, max(5.8, 3.8 + target["dist_tiles"] * 0.55))
            time.sleep(random.uniform(0.65, 0.85))

            while running:
                now = time.time()
                inv_poll = capture_inventory_state(get_slots_fn, ui_scale=ui_scale)
                cur_occ = sum(1 for info in inv_poll.values() if info["occupied"])

                # 1. Inventory just filled up -> switch straight to Firemaking!
                if cur_occ >= 28:
                    print("[AutoWoodcut] Inventory reached 28/28! Switching to Firemaking...")
                    break

                # 2. Gained a log!
                if cur_occ > last_occ:
                    last_occ = cur_occ
                    gained_any_log = True
                    last_progress_time = now
                    status_text = f"CHOP ({cur_occ}/28)"

                    # Check if the tree right beside us fell (normal 1-log trees vanish immediately)
                    # vs still standing (multi-log trees like Oak/Willow/Yew keep going!)
                    time.sleep(random.uniform(0.22, 0.34))
                    chk_shot = pyautogui.screenshot()
                    chk_bgr = cv2.cvtColor(np.array(chk_shot), cv2.COLOR_RGB2BGR)
                    chk_tile, found_fresh = _get_player_tile_with_fallback(chk_bgr, panel_left, last_tile_box)
                    if found_fresh:
                        last_tile_box = chk_tile
                    nearby_trees = detect_standing_trees(chk_bgr, chk_tile, panel_left=panel_left)
                    adjacent_still_up = any(t["dist_tiles"] <= 2.35 for t in nearby_trees)
                    if not adjacent_still_up:
                        # Tree fell into a stump -> move straight to next tree!
                        break

                # 3. Timeout check
                elapsed_since_progress = now - last_progress_time
                timeout_limit = 7.5 if gained_any_log else initial_timeout
                if elapsed_since_progress >= timeout_limit:
                    if not gained_any_log:
                        # Tree may have been chopped by someone else or blocked behind a wall -> blacklist briefly
                        blacklist.append((tx, ty, now + 12.0))
                        print(f"[AutoWoodcut] No log after {elapsed_since_progress:.1f}s -> blacklisting ({tx},{ty}) for 12s & rescanning.")
                    break

                time.sleep(0.20)

        except pyautogui.FailSafeException:
            print("[AutoWoodcut] PyAutoGUI fail-safe triggered (mouse in corner). Stopping.")
            running = False
            break
        except Exception as exc:
            print(f"[AutoWoodcut] Error in loop: {exc}")
            time.sleep(0.25)

    status_text = "OFF"
    print("[AutoWoodcut] Stopped.")


def toggle_autowoodcut(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn):
    """Start or stop the F4 auto-woodcutting + firemaking worker thread."""
    global running, worker_thread, status_text
    if not running:
        running = True
        status_text = "STARTING"
        worker_thread = threading.Thread(
            target=autowoodcut_worker,
            args=(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn),
            daemon=True,
        )
        worker_thread.start()
        print("[AutoWoodcut] STARTED! Press F4 again to stop.")
    else:
        running = False
        status_text = "OFF"
        print("[AutoWoodcut] Stopping...")
