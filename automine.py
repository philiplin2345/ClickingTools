from collections import deque
import math
import os
import random
import threading
import time
import cv2
import numpy as np
import pyautogui

running = False
worker_thread = None
status_text = "OFF"

CHAT_YOU_MANAGE_MINE_PATH = os.path.join("images", "chat_you_manage_to_mine_some.png")
CHAT_YOU_SWING_PICK_PATH = os.path.join("images", "chat_you_swing_pick.png")
CHAT_NO_ORE_AVAILABLE_PATH = os.path.join("images", "chat_no_ore_available.png")

_gray_template_cache = {}


def compute_mine_timeout_90(ore_intervals, confidence=0.90, roll_sec=2.4, prior_mean=4.8, prior_weight=3):
    """
    Compute an adaptive per-ore mining timeout based on the Bayesian-smoothed geometric
    roll model (matching autowoodcut.compute_chop_timeout_90) such that
    P(at least 1 ore mined within timeout) >= `confidence` (90%):

      1. Bayesian-smoothed mean inter-ore duration:
           mean_sec = (prior_weight * prior_mean + sum(ore_intervals)) / (prior_weight + len(ore_intervals))
      2. Estimated per-roll success probability:
           p_roll = clip(roll_sec / mean_sec, 0.06, 0.92)
      3. Exact rolls needed for 90% cumulative probability:
           1 - (1 - p_roll)^k = confidence  =>  k = ln(1 - confidence) / ln(1 - p_roll)
      4. Timeout in seconds (+ 1 OSRS tick 0.6s tick-alignment buffer):
           timeout = clip(k * roll_sec + 0.6, 4.8, 45.0)

    Automatically adapts to any Mining level, pickaxe tier, and rock type!
    Returns (timeout_sec, mean_sec, p_roll).
    """
    n = len(ore_intervals)
    mean_sec = (prior_weight * float(prior_mean) + float(sum(ore_intervals))) / float(prior_weight + n)
    p_roll = max(0.06, min(0.92, float(roll_sec) / max(1.2, mean_sec)))
    k_rolls = math.log(1.0 - float(confidence)) / math.log(1.0 - p_roll)
    timeout_sec = max(4.8, min(45.0, k_rolls * float(roll_sec) + 0.6))
    return timeout_sec, mean_sec, p_roll


def _load_gray_template(path, ui_scale=1.0):
    """Load a grayscale chatbox text template resized to `ui_scale`."""
    scale_key = round(float(ui_scale), 2)
    cache_key = (path, scale_key)
    if cache_key in _gray_template_cache:
        return _gray_template_cache[cache_key]
    if not os.path.exists(path):
        return None
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None
    if scale_key != 1.0:
        th, tw = img.shape[:2]
        rw = max(6, int(round(tw * scale_key)))
        rh = max(6, int(round(th * scale_key)))
        interp = cv2.INTER_AREA if scale_key < 1.0 else cv2.INTER_LINEAR
        img = cv2.resize(img, (rw, rh), interpolation=interp)
    _gray_template_cache[cache_key] = img
    return img


# ---------------------------------------------------------------------------
# Chatbox Message Detection ("You swing your pick at the rock." / "You manage to mine some <ore>.")
# ---------------------------------------------------------------------------

def locate_chatbox_bounds(screen_bgr, panel_left=1400):
    """
    Dynamically locate the bottom-left OSRS chatbox parchment area.
    Works for BOTH fullscreen and windowed RuneLite positioned anywhere on screen.
    Returns dict {"box": (cx1, cy1, cx2, cy2), "bottom_line_box": (bx1, by1, bx2, by2), "width": cw}
    or None if chatbox parchment is not visible.
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    sh, sw = screen_bgr.shape[:2]
    ry1 = 80
    ry2 = max(ry1 + 40, sh - 20)
    rx2 = min(sw, max(520, int(panel_left) + 40))

    roi = screen_bgr[ry1:ry2, 0:rx2]
    if roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    # Classic OSRS warm tan chatbox parchment (R > G > B)
    parch = (
        (r >= 160) & (r <= 225)
        & (g >= 145) & (g <= 210)
        & (b >= 115) & (b <= 178)
        & ((r - b) >= 20) & ((r - b) <= 58)
    ).astype(np.uint8)

    num, _, stats, _ = cv2.connectedComponentsWithStats(parch)
    if num <= 1:
        return None

    best_i = None
    best_area = 0
    for i in range(1, num):
        px, py, pw, ph, area = stats[i]
        if pw < 300 or ph < 90 or ph > 320 or area < 25000:
            continue
        aspect = pw / float(max(1, ph))
        if aspect < 2.2 or aspect > 7.5:
            continue
        if area > best_area:
            best_area = area
            best_i = i

    if best_i is None:
        return None

    px, py, pw, ph, _ = stats[best_i]
    cx1 = int(px)
    cy1 = int(ry1 + py)
    cx2 = int(px + pw)
    cy2 = int(ry1 + py + ph)

    # Bottom-most game message line sits at ~84%..100% of the normal chatbox parchment height
    bx1 = cx1
    bx2 = max(bx1 + 100, cx2 - 24)
    by1 = cy1 + int(round(ph * 0.84))
    by2 = min(sh, cy2)

    return {
        "box": (cx1, cy1, cx2, cy2),
        "bottom_line_box": (bx1, by1, bx2, by2),
        "width": int(pw),
    }


def classify_mining_chat_line(line_gray, ui_scale=1.0, threshold=0.72):
    """
    Classify the newest game chatbox line during Mining:
      - Returns "manage_mine" if it matches "You manage to mine some <ore>." (works for ALL ore types!)
      - Returns "no_ore"      if it matches "There is currently no ore available in this rock."
      - Returns "swing"       if it matches "You swing your pick at the rock."
      - Returns None otherwise.
    """
    if line_gray is None or line_gray.size == 0:
        return None
    lh, lw = line_gray.shape[:2]
    s = float(ui_scale)

    # 1. Check "You manage to mine some <ore>." first
    t_mine = _load_gray_template(CHAT_YOU_MANAGE_MINE_PATH, ui_scale=ui_scale)
    if t_mine is not None and lh >= t_mine.shape[0] and lw >= t_mine.shape[1]:
        r_m = cv2.matchTemplate(line_gray, t_mine, cv2.TM_CCOEFF_NORMED)
        _, v_m, _, loc_m = cv2.minMaxLoc(r_m)
        if float(v_m) >= threshold and loc_m[0] <= int(round(20 * s)):
            return "manage_mine"

    # 2. Check "There is currently no ore available in this rock."
    t_no = _load_gray_template(CHAT_NO_ORE_AVAILABLE_PATH, ui_scale=ui_scale)
    if t_no is not None and lh >= t_no.shape[0] and lw >= t_no.shape[1]:
        r_no = cv2.matchTemplate(line_gray, t_no, cv2.TM_CCOEFF_NORMED)
        _, v_no, _, loc_no = cv2.minMaxLoc(r_no)
        if float(v_no) >= threshold and loc_no[0] <= int(round(20 * s)):
            return "no_ore"

    # 3. Check "You swing your pick at the rock."
    t_sw = _load_gray_template(CHAT_YOU_SWING_PICK_PATH, ui_scale=ui_scale)
    if t_sw is not None and lh >= t_sw.shape[0] and lw >= t_sw.shape[1]:
        r_sw = cv2.matchTemplate(line_gray, t_sw, cv2.TM_CCOEFF_NORMED)
        _, v_sw, _, loc_sw = cv2.minMaxLoc(r_sw)
        if float(v_sw) >= threshold and loc_sw[0] <= int(round(20 * s)):
            return "swing"

    return None


def _inspect_chatbox_patch(chat_bgr, bottom_rel_y1, bottom_rel_y2):
    """
    Inspect a captured chatbox parchment image for:
      - `line_gray`: grayscale image of the newest bottom message line
      - `prev_line_gray`: grayscale image of the second-to-last message line (catches fast 2-line scroll, e.g. ore + gem)
      - `bottom_ink_mask` & `two_lines_ink_mask`: dark ink masks to detect any new chat scroll
      - `total_blue_px`: blue dialogue pixels across the chatbox (level-up detector)
    """
    blue_all = (chat_bgr[:, :, 0] > 140) & (chat_bgr[:, :, 1] < 45) & (chat_bgr[:, :, 2] < 45)
    total_blue_px = int(np.count_nonzero(blue_all))

    bh, bw = chat_bgr.shape[:2]
    y1 = max(0, min(bh - 2, bottom_rel_y1))
    y2 = max(y1 + 2, min(bh, bottom_rel_y2))
    x2 = max(20, bw - 24)
    line_bgr = chat_bgr[y1:y2, 0:x2]

    line_gray = cv2.cvtColor(line_bgr, cv2.COLOR_BGR2GRAY)
    bottom_ink_mask = line_gray < 95

    two_y1 = max(0, min(y1, int(round(bh * 0.68))))
    two_gray = cv2.cvtColor(chat_bgr[two_y1:y2, 0:x2], cv2.COLOR_BGR2GRAY)
    two_lines_ink_mask = two_gray < 95

    prev_y1 = max(0, int(round(bh * 0.71)))
    prev_y2 = max(prev_y1 + 2, min(bh, int(round(bh * 0.89))))
    prev_line_gray = cv2.cvtColor(chat_bgr[prev_y1:prev_y2, 0:x2], cv2.COLOR_BGR2GRAY)

    return {
        "line_gray": line_gray,
        "prev_line_gray": prev_line_gray,
        "bottom_ink_mask": bottom_ink_mask,
        "two_lines_ink_mask": two_lines_ink_mask,
        "total_blue_px": total_blue_px,
    }


def _snapshot_chatbox_state(chat_info):
    """Capture the chatbox region in one tiny screenshot and inspect bottom lines + level-up blue pixels."""
    if chat_info is None:
        return None
    cx1, cy1, cx2, cy2 = chat_info["box"]
    _, by1, _, by2 = chat_info["bottom_line_box"]
    shot = pyautogui.screenshot(region=(cx1, cy1, max(4, cx2 - cx1), max(4, cy2 - cy1)))
    chat_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return _inspect_chatbox_patch(chat_bgr, by1 - cy1, by2 - cy1)


# ---------------------------------------------------------------------------
# Player Tile & Universal Ground-Adaptive Rock Detection
# ---------------------------------------------------------------------------

def locate_cyan_player_tile(screen_bgr, panel_left=1400):
    """
    Locate the RuneLite cyan true-tile / player-tile border (#00FFFF) in the 3D game viewport.
    Supports zoomed-out through heavily zoomed-in cameras (tile size 24..750px) and windowed clients.
    Returns (x1, y1, x2, y2) or None.
    """
    sh, sw = screen_bgr.shape[:2]
    vx1 = 20
    vy1 = 70
    vx2 = min(sw - 20, max(500, int(panel_left) - 10))
    vy2 = max(vy1 + 100, sh - 60)

    roi = screen_bgr[vy1:vy2, vx1:vx2]
    if roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    # Cyan (#00FFFF) including anti-aliased thin border pixels when zoomed in
    cyan_mask = ((b >= 175) & (g >= 175) & (r <= 70) & (np.abs(b - g) <= 35)).astype(np.uint8)
    kernel = np.ones((11, 11), dtype=np.uint8)
    closed = cv2.morphologyEx(cyan_mask, cv2.MORPH_CLOSE, kernel)

    num, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    best_tile = None
    best_area = 0

    for i in range(1, num):
        tx, ty, tw, th, area = stats[i]
        # A 1x1 game tile from zoomed-out to heavily zoomed-in (including 4K/high-DPI displays)
        if 24 <= tw <= 750 and 22 <= th <= 750 and area >= 100:
            aspect = tw / float(max(1, th))
            if 0.55 <= aspect <= 1.75 and area > best_area:
                best_area = area
                best_tile = (
                    vx1 + int(tx),
                    vy1 + int(ty),
                    vx1 + int(tx + tw),
                    vy1 + int(ty + th),
                )

    return best_tile


def estimate_ground_lab(screen_bgr, tile_box, panel_left=1400):
    """
    Estimate the dominant local terrain color (in OpenCV CIE LAB) and color spread
    around the player's tile. Works on ANY terrain (desert sand, snow, grass, dirt,
    stone, caves) without hardcoded colors.
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    tw = max(40, tx2 - tx1)
    th = max(40, ty2 - ty1)

    vx1 = 100
    vy1 = 70
    vx2 = min(sw - 20, max(500, int(panel_left) - 10))
    vy2 = max(vy1 + 100, sh - 100)

    rx1 = max(vx1, tx1 - int(1.6 * tw))
    ry1 = max(vy1, ty1 - int(1.6 * th))
    rx2 = min(vx2, tx2 + int(1.6 * tw))
    ry2 = min(vy2, ty2 + int(1.6 * th))

    roi = screen_bgr[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32), 6.0

    # Exclude bright cyan player-tile border pixels
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    not_cyan = ~((b >= 190) & (g >= 190) & (r <= 60))

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    pts = lab[not_cyan]
    if len(pts) < 50:
        pts = lab.reshape(-1, 3)

    # Quantize LAB into 8-unit bins to find the dominant flat terrain mode
    q = (pts // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    best_key = uniq[int(np.argmax(counts))]
    ground_lab = np.median(pts[keys == best_key], axis=0).astype(np.float32)

    # Estimate terrain noise spread around the mode
    d_mode = np.linalg.norm(pts.astype(np.float32) - ground_lab, axis=1)
    near_ground = pts[d_mode < 18.0]
    ground_std = float(np.mean(np.std(near_ground, axis=0))) if len(near_ground) > 50 else 5.0
    return ground_lab, ground_std


def _build_cardinal_windows(tile_box, sw, sh):
    """
    Build the 4 cardinal adjacent tile search windows around `tile_box`.
    `north` uses a slightly larger bottom margin (0.16 * th) to keep clear of the player's head/hat.
    """
    tx1, ty1, tx2, ty2 = tile_box
    tw = max(40, tx2 - tx1)
    th = max(40, ty2 - ty1)

    raw_windows = {
        "north": (int(tx1 + 0.08 * tw), int(ty1 - 0.92 * th), int(tx2 - 0.08 * tw), int(ty1 - 0.16 * th)),
        "west":  (int(tx1 - 0.92 * tw), int(ty1 + 0.08 * th), int(tx1 - 0.08 * tw), int(ty2 - 0.08 * th)),
        "east":  (int(tx2 + 0.08 * tw), int(ty1 + 0.08 * th), int(tx2 + 0.92 * tw), int(ty2 - 0.08 * th)),
        "south": (int(tx1 + 0.08 * tw), int(ty2 + 0.08 * th), int(tx2 - 0.08 * tw), int(ty2 + 0.92 * th)),
    }

    clamped = {}
    for direction, (wx1, wy1, wx2, wy2) in raw_windows.items():
        wx1 = max(0, min(wx1, sw - 4))
        wy1 = max(0, min(wy1, sh - 4))
        wx2 = max(wx1 + 4, min(wx2, sw - 1))
        wy2 = max(wy1 + 4, min(wy2, sh - 1))
        clamped[direction] = (wx1, wy1, wx2, wy2)
    return clamped


def _trim_player_edge_mask(rock_mask, direction):
    """
    Exclude a thin strip (~14%) on the side bordering the player tile so pickaxe swings
    and player hats/arms don't pollute rock template comparison.
    """
    h, w = rock_mask.shape[:2]
    trimmed = rock_mask.copy()
    my = max(2, int(round(h * 0.14)))
    mx = max(2, int(round(w * 0.14)))
    if direction == "north":
        trimmed[max(0, h - my):, :] = 0
    elif direction == "south":
        trimmed[:min(h, my), :] = 0
    elif direction == "west":
        trimmed[:, max(0, w - mx):] = 0
    elif direction == "east":
        trimmed[:, :min(w, mx)] = 0

    if int(np.count_nonzero(trimmed)) < max(40, int(0.25 * np.count_nonzero(rock_mask))):
        return rock_mask
    return trimmed


def _rock_color_signature(sub_bgr, rock_mask):
    """
    Compute a size-invariant, tooltip-resistant color signature of a rock from its foreground pixels.
    Excludes dark hover-tooltip backgrounds (V < 35) and bright cyan tooltip text (B,G >= 170, R <= 80)
    so hovering 'Mine Rocks' over a rock or slight cyan-tile jitter never corrupts availability detection.
    """
    b = sub_bgr[:, :, 0].astype(np.int16)
    g = sub_bgr[:, :, 1].astype(np.int16)
    r = sub_bgr[:, :, 2].astype(np.int16)
    vmax = np.maximum(np.maximum(r, g), b)
    vmin = np.minimum(np.minimum(r, g), b)
    not_tooltip = (vmax >= 35) & ~((b >= 170) & (g >= 170) & (r <= 80))

    valid = (rock_mask > 0) & not_tooltip
    if int(np.count_nonzero(valid)) < 30:
        valid = rock_mask > 0
    if int(np.count_nonzero(valid)) < 20:
        valid = np.ones(sub_bgr.shape[:2], dtype=bool)

    lab = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    pts_lab = lab[valid]
    chroma = (vmax - vmin)[valid].astype(np.float32)
    v_vals = vmax[valid].astype(np.float32)
    return {
        "med_L": float(np.median(pts_lab[:, 0])),
        "med_A": float(np.median(pts_lab[:, 1])),
        "med_B": float(np.median(pts_lab[:, 2])),
        "med_chroma": float(np.median(chroma)),
        "p25_V": float(np.percentile(v_vals, 25)),
        "p85_V": float(np.percentile(v_vals, 85)),
    }


def _sig_distance(sig_a, sig_b):
    """Perceptual distance between two rock color signatures (LAB median + chroma median)."""
    if sig_a is None or sig_b is None:
        return 999.0
    return float(
        math.sqrt(
            (sig_a["med_L"] - sig_b["med_L"]) ** 2
            + (sig_a["med_A"] - sig_b["med_A"]) ** 2
            + (sig_a["med_B"] - sig_b["med_B"]) ** 2
            + (sig_a["med_chroma"] - sig_b["med_chroma"]) ** 2
        )
    )


def looks_like_depleted_stump(sig):
    """
    Universal OSRS depleted rock detector (works BEFORE any rock has ever been mined!):
    Every depleted rock stump in OSRS turns neutral matte mid-grey:
      - Low median chroma (med_chroma <= 12.0; rejects Copper=60, Iron=41, Basalt=17-20, Gold/Clay/Mithril/Addy/Rune/Amethyst)
      - Mid brightness (45 <= p25_V <= 95 and p85_V <= 110; rejects bright silver Tin/Silver p85_V>=125 and dark Coal p25_V<=40)
    """
    return (
        sig["med_chroma"] <= 12.0
        and 45.0 <= sig["p25_V"] <= 95.0
        and sig["p85_V"] <= 110.0
    )


def inspect_adjacent_rocks(screen_bgr, tile_box, panel_left=1400, rock_templates=None, blacklisted_dirs=None):
    """
    Universal ground-adaptive detector for the 4 cardinal adjacent tiles ('north', 'west', 'east', 'south').

    Works on ALL OSRS rock types (Copper, Tin, Clay, Iron, Silver, Coal, Gold, Mithril,
    Adamantite, Runite, Granite, Sandstone, Amethyst, Basalt, etc.) on ANY terrain:
      1. Estimates the local ground LAB color & variance around the player's cyan tile.
      2. Segments each adjacent tile for contiguous 3D foreground blobs distinct from the ground
         (morphological opening removes scattered pebbles and thin 1-2px RuneLite lines).
      3. Computes a size-invariant, tooltip-resistant color signature for each rock.
      4. Rejects depleted neutral-grey rock stumps IMMEDIATELY (even on frame 1 or after zoom/drop!)
         AND compares against learned unmined vs depleted color signatures when available.
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    tw = max(40, tx2 - tx1)
    th = max(40, ty2 - ty1)

    ground_lab, ground_std = estimate_ground_lab(screen_bgr, tile_box, panel_left=panel_left)
    diff_thresh = max(14.0, ground_std * 3.5)
    windows = _build_cardinal_windows(tile_box, sw, sh)
    rock_templates = rock_templates or {}
    shared_dep_sig = rock_templates.get("_shared_depleted_sig")
    blacklisted_dirs = blacklisted_dirs or set()

    results = {}
    for direction, (wx1, wy1, wx2, wy2) in windows.items():
        sub = screen_bgr[wy1:wy2, wx1:wx2]
        lab = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = np.linalg.norm(lab - ground_lab, axis=2)

        fg = (diff > diff_thresh).astype(np.uint8)
        k = max(5, int(round(min(sub.shape[:2]) * 0.06)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)

        total_px = max(1, sub.shape[0] * sub.shape[1])
        fg_frac = float(np.count_nonzero(opened)) / float(total_px)

        num, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
        max_area = 0
        best_label = -1
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area > max_area:
                max_area = area
                best_label = i
        max_comp_frac = float(max_area) / float(total_px)

        L = lab[:, :, 0]
        l_range = float(np.percentile(L, 92) - np.percentile(L, 8))

        is_rock = (
            direction not in blacklisted_dirs
            and fg_frac >= 0.14
            and max_comp_frac >= 0.06
            and l_range >= 18.0
        )

        # Extra guard for 'north': confirm rock pixels exist in the upper 72% of the window
        # so a tall player hat/helmet/cape protruding above the cyan tile never fakes a rock
        if is_rock and direction == "north":
            upper_h = max(8, int(round(sub.shape[0] * 0.72)))
            upper_opened = opened[:upper_h, :]
            upper_total = max(1, upper_opened.size)
            upper_fg_frac = float(np.count_nonzero(upper_opened)) / float(upper_total)
            u_num, _, u_stats, _ = cv2.connectedComponentsWithStats(upper_opened)
            u_max = max((int(u_stats[i, cv2.CC_STAT_AREA]) for i in range(1, u_num)), default=0)
            if upper_fg_frac < 0.12 or (float(u_max) / float(upper_total)) < 0.05:
                is_rock = False

        trimmed_mask = _trim_player_edge_mask(opened, direction)
        sig = _rock_color_signature(sub, trimmed_mask)

        # Determine availability:
        #   1. Reject neutral matte mid-grey depleted rock stumps immediately (even on frame 1 or after drop!)
        #   2. If we have learned size-invariant unmined vs depleted color signatures, compare directly!
        available = is_rock
        if is_rock:
            if looks_like_depleted_stump(sig):
                available = False
            else:
                tmpl = rock_templates.get(direction)
                dep_sig = tmpl.get("depleted_sig") if isinstance(tmpl, dict) else None
                unm_sig = tmpl.get("unmined_sig") if isinstance(tmpl, dict) else None
                if dep_sig is None:
                    dep_sig = shared_dep_sig
                if unm_sig is not None and dep_sig is not None:
                    d_unm = _sig_distance(sig, unm_sig)
                    d_dep = _sig_distance(sig, dep_sig)
                    available = (d_unm + 2.0) < d_dep
                elif dep_sig is not None and _sig_distance(sig, dep_sig) <= 7.5:
                    available = False

        # Center click box squarely on the rock's largest foreground blob (avoiding player head on north)
        if is_rock and best_label > 0:
            blob_mask = (labels == best_label)
            if direction == "north":
                upper_h = max(8, int(round(sub.shape[0] * 0.75)))
                upper_blob = blob_mask[:upper_h, :]
                if int(np.count_nonzero(upper_blob)) >= 40:
                    ys, xs = np.where(upper_blob)
                else:
                    ys, xs = np.where(blob_mask)
            else:
                ys, xs = np.where(blob_mask)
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
            "is_rock": is_rock,
            "available": available,
            "fg_frac": fg_frac,
            "max_comp_frac": max_comp_frac,
            "l_range": l_range,
            "rock_mask": trimmed_mask,
            "lab": lab,
            "sig": sig,
            "click_box": click_box,
        }

    return results


# ---------------------------------------------------------------------------
# Inventory Occupancy & Safe Shift-Drop of All Ores
# ---------------------------------------------------------------------------

def _slot_is_occupied(slot_bgr, ui_scale=1.0):
    """
    Return True if an OSRS inventory slot contains an item.
    Works reliably on BOTH transparent side panels (where empty slots show sand/grass/snow behind them)
    AND classic opaque dark-brown stone inventory panels.
    """
    if slot_bgr is None or slot_bgr.size == 0:
        return False

    b = slot_bgr[:, :, 0].astype(np.int16)
    g = slot_bgr[:, :, 1].astype(np.int16)
    r = slot_bgr[:, :, 2].astype(np.int16)

    scale_sq = max(0.45, float(ui_scale) ** 2)

    # 1. Pure-black OSRS 1px item outline + Canny edge energy (works on transparent & opaque panels)
    dark25 = int(np.count_nonzero((b < 25) & (g < 25) & (r < 25)))
    if dark25 >= max(12, int(round(18 * scale_sq))):
        edges = cv2.Canny(cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY), 50, 150)
        edge_px = int(np.count_nonzero(edges))
        if edge_px >= max(65, int(round(105 * scale_sq))):
            return True

    # 2. Fallback for opaque brown-stone inventory (~BGR 41, 53, 62)
    med_b = float(np.median(b))
    med_g = float(np.median(g))
    med_r = float(np.median(r))
    if abs(med_b - 41) <= 12 and abs(med_g - 53) <= 12 and abs(med_r - 62) <= 12:
        fg = (np.abs(b - 41) > 15) | (np.abs(g - 53) > 15) | (np.abs(r - 62) > 15)
        return int(np.count_nonzero(fg)) >= max(45, int(round(80 * scale_sq)))

    return False


def _slot_has_stack_count(slot_bgr):
    """
    Return True if an inventory slot displays OSRS stack count digits in its top-left corner
    (bright yellow #FFFF00, white #FFFFFF, or green #00FF80 stack numbers like coins/runes/arrows).
    Stackable items are never ores and should never be unlocked from pre-existing slots.
    """
    if slot_bgr is None or slot_bgr.size == 0:
        return False
    h, w = slot_bgr.shape[:2]
    tl = slot_bgr[:max(8, int(h * 0.40)), :max(10, int(w * 0.65))]
    b = tl[:, :, 0].astype(np.int16)
    g = tl[:, :, 1].astype(np.int16)
    r = tl[:, :, 2].astype(np.int16)
    yellow = (r >= 220) & (g >= 220) & (b <= 40)
    white = (r >= 235) & (g >= 235) & (b >= 235)
    green = (g >= 220) & (r <= 40) & (b <= 150)
    return int(np.count_nonzero(yellow | white | green)) >= 6


def _extract_item_signature(slot_bgr):
    """
    Extract a normalized (32x32 BGR, 32x32 grayscale) signature of an inventory item
    from the central portion of a slot for comparing whether two slots hold the same ore.
    """
    h, w = slot_bgr.shape[:2]
    my = max(1, int(h * 0.08))
    mx = max(1, int(w * 0.08))
    crop = slot_bgr[my:max(my + 4, h - my), mx:max(mx + 4, w - mx)]
    bgr32 = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    gray32 = cv2.cvtColor(bgr32, cv2.COLOR_BGR2GRAY)
    return bgr32, gray32


def _sprites_match(sig_a, sig_b, corr_thresh=0.88, color_thresh=18.0):
    """Return True if two inventory slot signatures represent the exact same item sprite."""
    bgr_a, gray_a = sig_a
    bgr_b, gray_b = sig_b
    res = cv2.matchTemplate(gray_a, gray_b, cv2.TM_CCOEFF_NORMED)
    corr = float(res[0, 0])
    if corr < corr_thresh:
        return False
    color_diff = float(np.mean(np.abs(bgr_a.astype(np.float32) - bgr_b.astype(np.float32))))
    return color_diff <= color_thresh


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


def _unlock_matching_preexisting_ores(inv_state, locked_slots, mined_ore_sigs):
    """
    Unlock any pre-existing non-stackable slots in `locked_slots` whose sprite matches
    an ore newly mined during this session (e.g. player already had 5 copper ores before pressing F5).
    """
    if not mined_ore_sigs or not locked_slots:
        return 0
    to_unlock = []
    for rc in list(locked_slots):
        occ, _, slot_bgr = inv_state.get(rc, (False, None, None))
        if not occ or slot_bgr is None or _slot_has_stack_count(slot_bgr):
            continue
        sig = _extract_item_signature(slot_bgr)
        if any(_sprites_match(sig, ore_sig, corr_thresh=0.88, color_thresh=18.0) for ore_sig in mined_ore_sigs):
            to_unlock.append(rc)
    for rc in to_unlock:
        locked_slots.discard(rc)
    if to_unlock:
        print(f"[AutoMine] Matched {len(to_unlock)} pre-existing ore slot(s) to newly mined ore -> unlocked for dropping.")
    return len(to_unlock)


def _unlock_dominant_full_inventory_ores(inv_state, locked_slots, min_cluster_size=10):
    """
    If the user starts F5 with an already 28/28 full inventory, find any dominant cluster
    of >= `min_cluster_size` identical non-stackable items (e.g. 27 copper ores + 1 pickaxe)
    and unlock those ore slots so powermining can immediately drop & resume!
    """
    candidates = []
    for rc in sorted(locked_slots):
        occ, _, slot_bgr = inv_state.get(rc, (False, None, None))
        if occ and slot_bgr is not None and not _slot_has_stack_count(slot_bgr):
            candidates.append((rc, _extract_item_signature(slot_bgr)))

    clusters = []
    for rc, sig in candidates:
        placed = False
        for cluster in clusters:
            if _sprites_match(sig, cluster[0][1], corr_thresh=0.90, color_thresh=15.0):
                cluster.append((rc, sig))
                placed = True
                break
        if not placed:
            clusters.append([(rc, sig)])

    unlocked = 0
    for cluster in clusters:
        if len(cluster) >= min_cluster_size:
            for rc, _ in cluster:
                locked_slots.discard(rc)
                unlocked += 1
    if unlocked:
        print(f"[AutoMine] Full 28/28 inventory at start: identified {unlocked} identical ore slots to drop (keeping {len(locked_slots)} unique/stack items).")
    return unlocked


def shift_drop_mined_slots(get_slots_fn, locked_slots, click_fn, ui_scale=1.0, ensure_inv_open_fn=None, mined_ore_sigs=None):
    """
    Ensure Inventory tab is open, unlock any pre-existing slots matching newly mined ores,
    then hold Shift and rapidly click all unlocked occupied slots in zigzag order.
    """
    global status_text
    if ensure_inv_open_fn is not None:
        if not ensure_inv_open_fn():
            print("[AutoMine] Could not open Inventory tab before dropping; skipping drop.")
            return 0
        time.sleep(random.uniform(0.06, 0.11))

    inv_state = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)

    # Learn ore sprites from newly occupied unlocked slots before matching pre-existing ones
    if mined_ore_sigs is not None:
        for rc, (occ, _, slot_bgr) in inv_state.items():
            if occ and rc not in locked_slots and slot_bgr is not None and not _slot_has_stack_count(slot_bgr):
                sig = _extract_item_signature(slot_bgr)
                if not any(_sprites_match(sig, s, corr_thresh=0.90, color_thresh=15.0) for s in mined_ore_sigs):
                    mined_ore_sigs.append(sig)
        _unlock_matching_preexisting_ores(inv_state, locked_slots, mined_ore_sigs)

    to_drop = []
    for row, col, _, click_box in get_slots_fn(zigzag=True, detect_hw_base=20, detect_hh_base=18):
        if (row, col) in locked_slots:
            continue
        occ, _, _ = inv_state.get((row, col), (False, click_box, None))
        if occ:
            to_drop.append((row, col, click_box))

    if not to_drop:
        return 0

    status_text = f"DROPPING ({len(to_drop)})"
    print(f"[AutoMine] Inventory full -> Shift-dropping {len(to_drop)} ore slots (preserving {len(locked_slots)} locked slots)...")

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
        pyautogui.keyUp("shiftleft", _pause=False)

    time.sleep(random.uniform(0.18, 0.26))
    return len(to_drop)


# ---------------------------------------------------------------------------
# Main Universal Powermining Worker
# ---------------------------------------------------------------------------

def automine_worker(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    is_inv_open_fn=None,
    ensure_inv_open_fn=None,
):
    """
    Universal OSRS Powermining loop (toggled by F5):
      1. Opens the Inventory tab if needed and snapshots starting occupied slots as `locked_slots`
         so your pickaxe, teleports, coins, and gear are never dropped.
      2. Anchors the bottom-left chatbox to watch for:
           - "You swing your pick at the rock."
           - "You manage to mine some <ore type>." (works for ALL ores!)
           - Mining Level-Up dialogue (blue chatbox text)
      3. Locates your Cyan Player Tile (#00FFFF) and uses ground-adaptive 3D rock segmentation
         to detect which adjacent cardinal tiles ('north', 'west', 'east', 'south') contain real rocks.
      4. Clicks an available rock and waits patiently for "You manage to mine some <ore>."
         (or Level-Up / inventory +1 backup) using an adaptive 90%-confidence expected mining
         timeout (`compute_mine_timeout_90`, matching woodcutting) before clicking the next rock!
      5. Whenever all 28 inventory slots are full, Shift-drops all mined & matching ore slots and resumes.
    """
    global running, status_text
    status_text = "STARTING"
    ui_scale = get_ui_scale_fn()

    # 0. Make sure the Inventory tab is open BEFORE snapshotting starting items!
    if ensure_inv_open_fn is not None:
        if not ensure_inv_open_fn():
            print("[AutoMine] Warning: Could not verify Inventory tab is open. Please open your Inventory tab!")
        else:
            time.sleep(random.uniform(0.08, 0.14))

    # 1. Snapshot starting inventory slots so we never drop pre-existing gear/items
    init_inv = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
    locked_slots = {rc for rc, (occ, _, _) in init_inv.items() if occ}
    mined_ore_sigs = []

    if len(locked_slots) >= 28:
        unlocked = _unlock_dominant_full_inventory_ores(init_inv, locked_slots, min_cluster_size=10)
        if unlocked == 0:
            print("[AutoMine] Warning: Inventory is 28/28 full with no obvious ore cluster; free at least 1 slot or drop ores manually.")
    else:
        print(f"[AutoMine] Locked {len(locked_slots)} pre-existing inventory slots ({28 - len(locked_slots)} free slots for ore).")

    rotation_order = ["north", "west", "east", "south"]
    active_rock_dirs = None
    blacklisted_dirs = set()
    rock_templates = {}
    no_change_strikes = {}
    last_tile_box = None
    anchor_tile_center = None
    current_dir_idx = 0

    chat_info = None
    chat_swing_confirmed_ever = False
    ore_intervals = deque(maxlen=20)
    wait_respawn_since = None

    while running:
        try:
            ui_scale = get_ui_scale_fn()
            panel_left = get_panel_left_fn()

            # Check if inventory is full (ensure Inventory tab is open so we never misread Prayer/Magic icons)
            if len(locked_slots) < 28:
                inv_tab_ok = True
                if is_inv_open_fn is not None and not is_inv_open_fn():
                    inv_tab_ok = bool(ensure_inv_open_fn()) if ensure_inv_open_fn is not None else False
                    if inv_tab_ok:
                        time.sleep(random.uniform(0.06, 0.10))

                if inv_tab_ok:
                    inv_now = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
                    occupied_count = sum(1 for occ, _, _ in inv_now.values() if occ)

                    # Learn newly mined ore sprites as soon as they appear
                    for rc, (occ, _, slot_bgr) in inv_now.items():
                        if occ and rc not in locked_slots and slot_bgr is not None and not _slot_has_stack_count(slot_bgr):
                            sig = _extract_item_signature(slot_bgr)
                            if not any(_sprites_match(sig, s, corr_thresh=0.90, color_thresh=15.0) for s in mined_ore_sigs):
                                mined_ore_sigs.append(sig)
                                _unlock_matching_preexisting_ores(inv_now, locked_slots, mined_ore_sigs)

                    if occupied_count >= 28:
                        dropped = shift_drop_mined_slots(
                            get_slots_fn,
                            locked_slots,
                            click_fn,
                            ui_scale=ui_scale,
                            ensure_inv_open_fn=ensure_inv_open_fn,
                            mined_ore_sigs=mined_ore_sigs,
                        )
                        if not running:
                            break
                        # Clear learned rock depletion templates after dropping so stale arm/idle diffs
                        # can NEVER leave the miner stuck in WAIT RESPAWN after a drop cycle!
                        rock_templates.clear()
                        no_change_strikes.clear()
                        wait_respawn_since = None
                        inv_now = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
                        occupied_count = sum(1 for occ, _, _ in inv_now.values() if occ)
                        print(f"[AutoMine] Dropped {dropped} ore(s) (inv={occupied_count}/28) -> resuming mining.")
                else:
                    occupied_count = None
            else:
                occupied_count = None

            shot = pyautogui.screenshot()
            screen_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

            # Anchor chatbox for "You swing your pick at the rock." & "You manage to mine some <ore>." detection
            if chat_info is None:
                cand_chat = locate_chatbox_bounds(screen_bgr, panel_left=panel_left)
                if cand_chat is not None:
                    chat_info = cand_chat
                    print(f"[AutoMine] Anchored chatbox at {chat_info['box']} for 'You manage to mine some <ore>.' detection.")

            tile_box = locate_cyan_player_tile(screen_bgr, panel_left=panel_left)
            if tile_box is not None:
                cur_cx = 0.5 * (tile_box[0] + tile_box[2])
                cur_cy = 0.5 * (tile_box[1] + tile_box[3])
                cur_tw = max(40, tile_box[2] - tile_box[0])
                cur_th = max(40, tile_box[3] - tile_box[1])
                if anchor_tile_center is not None:
                    shift = max(abs(cur_cx - anchor_tile_center[0]), abs(cur_cy - anchor_tile_center[1]))
                    # Only reset on genuine player step / large camera pan (not 10-20px cyan border jitter)
                    if shift > max(28.0, 0.28 * min(cur_tw, cur_th)):
                        rock_templates.clear()
                        active_rock_dirs = None
                        no_change_strikes.clear()
                        wait_respawn_since = None
                        anchor_tile_center = (cur_cx, cur_cy)
                else:
                    anchor_tile_center = (cur_cx, cur_cy)
                last_tile_box = tile_box
            elif last_tile_box is not None:
                tile_box = last_tile_box
            else:
                status_text = "NO CYAN TILE"
                print("[AutoMine] Could not find Cyan Player Tile (#00FFFF) on screen! Make sure RuneLite Tile Indicators (Current Tile) is visible.")
                time.sleep(0.35)
                continue

            rocks = inspect_adjacent_rocks(
                screen_bgr,
                tile_box,
                panel_left=panel_left,
                rock_templates=rock_templates,
                blacklisted_dirs=blacklisted_dirs,
            )

            # Discover adjacent rock directions (never empty ground)
            detected_rocks = [d for d in rotation_order if rocks[d]["is_rock"]]
            if not active_rock_dirs:
                if detected_rocks:
                    active_rock_dirs = detected_rocks
                    summary = ", ".join(
                        f"{d}(fg={rocks[d]['fg_frac']:.2f},L={rocks[d]['l_range']:.0f})"
                        for d in active_rock_dirs
                    )
                    print(f"[AutoMine] Detected adjacent rocks around {tile_box}: {summary}")
                else:
                    status_text = "WAIT ROCKS"
                    time.sleep(0.25)
                    continue
            else:
                for d in detected_rocks:
                    if d not in active_rock_dirs and d not in blacklisted_dirs:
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
                now_w = time.time()
                if wait_respawn_since is None:
                    wait_respawn_since = now_w
                # Safety timeout: never freeze forever in WAIT RESPAWN if a depleted template went stale!
                _, est_mean_w, _ = compute_mine_timeout_90(ore_intervals, confidence=0.90)
                max_respawn_wait = max(6.5, min(18.0, est_mean_w * 2.2))
                if (now_w - wait_respawn_since) >= max_respawn_wait:
                    print(f"[AutoMine] WAIT RESPAWN exceeded {max_respawn_wait:.1f}s -> clearing stale rock templates & resuming.")
                    rock_templates.clear()
                    wait_respawn_since = None
                    continue
                status_text = "WAIT RESPAWN"
                time.sleep(0.12)
                continue

            wait_respawn_since = None

            target_info = rocks[chosen_dir]
            wx1, wy1, wx2, wy2 = target_info["window"]
            before_sig = target_info["sig"]
            rock_mask = target_info["rock_mask"]
            inv_before = occupied_count
            pre_cx = 0.5 * (tile_box[0] + tile_box[2])
            pre_cy = 0.5 * (tile_box[1] + tile_box[3])
            tw = max(40, tile_box[2] - tile_box[0])
            th = max(40, tile_box[3] - tile_box[1])

            # Snapshot chatbox state BEFORE clicking the rock
            prev_chat_state = _snapshot_chatbox_state(chat_info) if chat_info is not None else None
            prev_blue_px = prev_chat_state["total_blue_px"] if prev_chat_state is not None else 0

            # Adaptive 90%-confidence expected mining timeout (same geometric model as autowoodcut!)
            mine_timeout, est_mean, est_p = compute_mine_timeout_90(ore_intervals, confidence=0.90)

            # Click the chosen rock!
            status_text = f"MINE {chosen_dir.upper()} ({mine_timeout:.1f}s)"
            click_fn(target_info["click_box"])
            print(
                f"[AutoMine] Mining '{chosen_dir}' rock at {target_info['click_box']} "
                f"(ch={before_sig['med_chroma']:.1f}, mean={est_mean:.1f}s, t90={mine_timeout:.1f}s)"
            )

            mine_start = time.time()
            swing_start = mine_start
            swinging = False
            mined_reason = None
            hit_no_ore = False
            stolen_hits = 0
            last_inv_poll = 0.0
            time.sleep(random.uniform(0.35, 0.45))

            # Safety guard: if clicking moved our Cyan Player Tile, it was walkable ground (not a rock!)
            if running:
                guard_shot = pyautogui.screenshot()
                guard_bgr = cv2.cvtColor(np.array(guard_shot), cv2.COLOR_RGB2BGR)
                new_tile = locate_cyan_player_tile(guard_bgr, panel_left=panel_left)
                if new_tile is not None:
                    new_cx = 0.5 * (new_tile[0] + new_tile[2])
                    new_cy = 0.5 * (new_tile[1] + new_tile[3])
                    if abs(new_cx - pre_cx) > tw * 0.30 or abs(new_cy - pre_cy) > th * 0.30:
                        print(f"[AutoMine] Safety guard: player tile moved after clicking '{chosen_dir}' -> blacklisting '{chosen_dir}' as non-rock!")
                        blacklisted_dirs.add(chosen_dir)
                        rock_templates.pop(chosen_dir, None)
                        if chosen_dir in active_rock_dirs:
                            active_rock_dirs.remove(chosen_dir)
                        active_rock_dirs = None
                        anchor_tile_center = (new_cx, new_cy)
                        last_tile_box = new_tile
                        continue

            # Wait patiently for "You manage to mine some <ore>." (or Level-Up / inv +1 backup),
            # bounded by the adaptive 90%-confidence expected mining timeout (`mine_timeout`).
            while running:
                now = time.time()
                elapsed_from_swing = now - swing_start
                if elapsed_from_swing >= mine_timeout:
                    print(f"[AutoMine] Reached 90% timeout ({mine_timeout:.1f}s) on '{chosen_dir}' -> rotating.")
                    break

                # --- Signal A: Chatbox ("You swing..." / "You manage to mine some..." / "There is currently no ore..." / Level-Up) ---
                if chat_info is not None and prev_chat_state is not None:
                    cur_chat = _snapshot_chatbox_state(chat_info)
                    if cur_chat is not None:
                        if cur_chat["total_blue_px"] >= 100 and prev_blue_px < 60:
                            mined_reason = f"mining_levelup (blue={cur_chat['total_blue_px']}px)"
                            prev_chat_state = cur_chat
                            prev_blue_px = cur_chat["total_blue_px"]
                        else:
                            prev_two = prev_chat_state["two_lines_ink_mask"]
                            cur_two = cur_chat["two_lines_ink_mask"]
                            ink_diff = (
                                int(np.count_nonzero(cur_two != prev_two))
                                if cur_two.shape == prev_two.shape
                                else 999
                            )
                            if ink_diff >= 35:
                                kind = classify_mining_chat_line(cur_chat["line_gray"], ui_scale=ui_scale)
                                # If 2 messages printed in one tick (e.g. ore + uncut gem), check 2nd-from-bottom line too
                                if kind is None:
                                    prev_line_kind = classify_mining_chat_line(cur_chat["prev_line_gray"], ui_scale=ui_scale)
                                    old_bot_kind = classify_mining_chat_line(prev_chat_state["line_gray"], ui_scale=ui_scale)
                                    if prev_line_kind == "manage_mine" and old_bot_kind != "manage_mine":
                                        kind = "manage_mine"

                                if kind == "no_ore":
                                    hit_no_ore = True
                                    prev_chat_state = cur_chat
                                    prev_blue_px = cur_chat["total_blue_px"]
                                    # Immediately learn this depleted signature and rotate without stalling!
                                    sub_dep = cv2.cvtColor(np.array(pyautogui.screenshot(region=(wx1, wy1, max(4, wx2 - wx1), max(4, wy2 - wy1)))), cv2.COLOR_RGB2BGR)
                                    dep_sig_now = _rock_color_signature(sub_dep, rock_mask)
                                    rock_templates["_shared_depleted_sig"] = dep_sig_now
                                    if isinstance(rock_templates.get(chosen_dir), dict):
                                        rock_templates[chosen_dir]["depleted_sig"] = dep_sig_now
                                    print(f"[AutoMine] Chat: 'There is currently no ore available' on '{chosen_dir}' -> skipping immediately.")
                                    break
                                elif kind == "swing" and not swinging:
                                    swinging = True
                                    chat_swing_confirmed_ever = True
                                    swing_start = now
                                    prev_chat_state = cur_chat
                                    prev_blue_px = cur_chat["total_blue_px"]
                                    print(f"[AutoMine] Chat: 'You swing your pick at the rock.' -> waiting for 'You manage to mine some...' (t90={mine_timeout:.1f}s)")
                                elif kind == "manage_mine":
                                    mined_reason = "chat_you_manage_to_mine_some"
                                    prev_chat_state = cur_chat
                                    prev_blue_px = cur_chat["total_blue_px"]

                # --- Signal B: Inventory +1 ore gain backup (if chatbox is hidden/filtered or missed) ---
                if mined_reason is None and inv_before is not None and (now - last_inv_poll) >= 0.22:
                    last_inv_poll = now
                    if is_inv_open_fn is None or is_inv_open_fn():
                        inv_check = capture_inventory_occupancy(get_slots_fn, ui_scale=ui_scale)
                        cur_occ = sum(1 for occ, _, _ in inv_check.values() if occ)
                        if cur_occ > inv_before:
                            mined_reason = f"inv_gained ({inv_before}->{cur_occ})"

                if mined_reason is not None:
                    # Record ore mining duration to continuously adapt the 90% timeout!
                    ore_dt = max(1.2, min(35.0, now - swing_start))
                    ore_intervals.append(ore_dt)
                    new_t90, new_mean, new_p = compute_mine_timeout_90(ore_intervals, confidence=0.90)
                    no_change_strikes[chosen_dir] = 0
                    print(
                        f"[AutoMine] Ore mined on '{chosen_dir}'! ({mined_reason}, dt={ore_dt:.1f}s, "
                        f"mean={new_mean:.1f}s, p={new_p*100:.0f}%, t90={new_t90:.1f}s)"
                    )

                    # Brief settle so the rock's depleted model renders, then learn size-invariant color signatures
                    time.sleep(random.uniform(0.10, 0.16))
                    sub_shot2 = pyautogui.screenshot(region=(wx1, wy1, max(4, wx2 - wx1), max(4, wy2 - wy1)))
                    sub_bgr2 = cv2.cvtColor(np.array(sub_shot2), cv2.COLOR_RGB2BGR)
                    after_sig = _rock_color_signature(sub_bgr2, rock_mask)
                    if _sig_distance(before_sig, after_sig) >= 8.0 or looks_like_depleted_stump(after_sig):
                        rock_templates[chosen_dir] = {
                            "unmined_sig": before_sig,
                            "depleted_sig": after_sig,
                        }
                        rock_templates["_shared_depleted_sig"] = after_sig
                    break

                # --- Signal C: Stolen-rock check using size-invariant color signature ---
                if (now - mine_start) >= 0.70:
                    sub_shot = pyautogui.screenshot(region=(wx1, wy1, max(4, wx2 - wx1), max(4, wy2 - wy1)))
                    sub_bgr = cv2.cvtColor(np.array(sub_shot), cv2.COLOR_RGB2BGR)
                    cur_sig = _rock_color_signature(sub_bgr, rock_mask)
                    tmpl = rock_templates.get(chosen_dir)
                    dep_sig = tmpl.get("depleted_sig") if isinstance(tmpl, dict) else rock_templates.get("_shared_depleted_sig")
                    is_now_dep = looks_like_depleted_stump(cur_sig) or (
                        dep_sig is not None and (_sig_distance(cur_sig, dep_sig) + 3.0) < _sig_distance(cur_sig, before_sig)
                    )
                    if is_now_dep:
                        stolen_hits += 1
                        if stolen_hits >= 3:
                            print(f"[AutoMine] '{chosen_dir}' rock depleted before ore gained (stolen/empty) -> rotating.")
                            break
                    else:
                        stolen_hits = 0

                # --- Early exit if we clicked an already-depleted rock before learning its template ---
                if chat_swing_confirmed_ever and not swinging and (now - mine_start) >= 2.2:
                    print(f"[AutoMine] No 'You swing your pick...' within 2.2s on '{chosen_dir}' (likely depleted) -> rotating.")
                    break

                time.sleep(0.10)

            if mined_reason is None and not hit_no_ore:
                strikes = no_change_strikes.get(chosen_dir, 0) + 1
                no_change_strikes[chosen_dir] = strikes
                other_working = any(no_change_strikes.get(d, 0) == 0 for d in active_rock_dirs if d != chosen_dir)
                if strikes >= 3 and other_working:
                    print(f"[AutoMine] '{chosen_dir}' produced no ore 3 times -> skipping as non-mineable object.")
                    blacklisted_dirs.add(chosen_dir)
                    if chosen_dir in active_rock_dirs:
                        active_rock_dirs.remove(chosen_dir)

        except pyautogui.FailSafeException:
            print("[AutoMine] PyAutoGUI fail-safe triggered (mouse in corner). Stopping.")
            running = False
            break
        except Exception as exc:
            print(f"[AutoMine] Error in loop: {exc}")
            time.sleep(0.20)

    status_text = "OFF"
    print("[AutoMine] Stopped.")


def toggle_automine(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    is_inv_open_fn=None,
    ensure_inv_open_fn=None,
):
    """Start or stop the F5 auto-miner worker thread."""
    global running, worker_thread, status_text
    if not running:
        running = True
        status_text = "STARTING"
        worker_thread = threading.Thread(
            target=automine_worker,
            args=(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn, is_inv_open_fn, ensure_inv_open_fn),
            daemon=True,
        )
        worker_thread.start()
        print("[AutoMine] STARTED! Press F5 again to stop.")
    else:
        running = False
        status_text = "OFF"
        print("[AutoMine] Stopping...")
