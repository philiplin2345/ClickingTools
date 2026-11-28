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

TINDERBOX_TEMPLATE_PATH = os.path.join("images", "tinderbox.png")
LOGS_TEMPLATE_PATH = os.path.join("images", "logs.png")
FM_XP_ICON_PATH = os.path.join("images", "fm_xp_icon.png")
XP_TOTAL_ICON_PATH = os.path.join("images", "xp_total_icon.png")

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


def locate_player_tile(screen_bgr, panel_left=1400):
    """
    Locate the RuneLite cyan true-tile / player-tile border (#00FFFF) in the 3D game viewport.
    Supports normal and zoomed-out camera distances (tile sizes 24..260px).
    Returns (x1, y1, x2, y2) or None.
    """
    sh, sw = screen_bgr.shape[:2]
    vx1 = 100
    vy1 = 70
    vx2 = min(sw - 40, max(500, int(panel_left) - 10))
    vy2 = max(vy1 + 100, sh - 100)

    roi = screen_bgr[vy1:vy2, vx1:vx2]
    if roi.size == 0:
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    cyan_mask = ((b >= 200) & (g >= 200) & (r <= 50) & (np.abs(b - g) <= 28)).astype(np.uint8)
    kernel = np.ones((7, 7), dtype=np.uint8)
    closed = cv2.morphologyEx(cyan_mask, cv2.MORPH_CLOSE, kernel)

    num, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    best_tile = None
    best_area = 0

    for i in range(1, num):
        tx, ty, tw, th, area = stats[i]
        if 24 <= tw <= 260 and 22 <= th <= 260 and area >= 80:
            aspect = tw / float(max(1, th))
            if 0.55 <= aspect <= 1.75 and area > best_area:
                best_area = area
                best_tile = (vx1 + int(tx), vy1 + int(ty), vx1 + int(tx + tw), vy1 + int(ty + th))

    return best_tile


def slot_is_occupied(slot_bgr, ui_scale=1.0):
    """
    Return True if an OSRS inventory slot contains an item.
    Works reliably on BOTH transparent side panels (where empty slots show grass/walls/fences behind them)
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

    # 1. Pure-black OSRS 1px item outline + edge energy (works on BOTH transparent and opaque panels)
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


def match_masked_template_in_slot(slot_bgr, tmpl_bgr, mask):
    """
    Match an opaque-interior masked OSRS item template inside an inventory slot patch.
    Immune to transparent inventory background variations.
    Returns float confidence score (or -1.0 if invalid).
    """
    if slot_bgr is None or tmpl_bgr is None or mask is None:
        return -1.0
    sh, sw = slot_bgr.shape[:2]
    th, tw = tmpl_bgr.shape[:2]
    if sh < th or sw < tw:
        pad_y = max(0, (th - sh + 1) // 2 + 1)
        pad_x = max(0, (tw - sw + 1) // 2 + 1)
        slot_bgr = cv2.copyMakeBorder(slot_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(slot_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED, mask=mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    return float(res.max())


def capture_inventory_state(get_slots_fn, ui_scale=1.0, screen_bgr=None):
    """
    Capture the 28-slot inventory grid (either from a provided full `screen_bgr` or a fresh
    single region screenshot) and return a dict:
      {(row, col): {"occupied": bool, "click_box": (x1,y1,x2,y2), "detect_box": (x1,y1,x2,y2), "bgr": ndarray}}
    """
    slots = get_slots_fn(zigzag=False, detect_hw_base=26, detect_hh_base=24)
    ux1 = max(0, min(s[2][0] for s in slots) - 2)
    uy1 = max(0, min(s[2][1] for s in slots) - 2)
    ux2 = max(s[2][2] for s in slots) + 2
    uy2 = max(s[2][3] for s in slots) + 2

    if screen_bgr is not None:
        sh, sw = screen_bgr.shape[:2]
        inv_bgr = screen_bgr[uy1:min(sh, uy2), ux1:min(sw, ux2)]
    else:
        shot = pyautogui.screenshot(region=(ux1, uy1, ux2 - ux1, uy2 - uy1))
        inv_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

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
    """Find the inventory slot containing the Tinderbox via masked RGBA template matching."""
    tb_bgr, tb_mask = _load_rgba_template(TINDERBOX_TEMPLATE_PATH, ui_scale=ui_scale)
    if tb_bgr is None:
        return None

    best = None
    best_score = threshold
    for rc, info in inv_state.items():
        if not info["occupied"]:
            continue
        score = match_masked_template_in_slot(info["bgr"], tb_bgr, tb_mask)
        if score >= best_score:
            best_score = score
            best = (rc, info["click_box"], score)
    return best


def is_logs_slot(slot_bgr, ui_scale=1.0, threshold=0.72):
    """Return True if `slot_bgr` matches the OSRS Logs sprite."""
    lg_bgr, lg_mask = _load_rgba_template(LOGS_TEMPLATE_PATH, ui_scale=ui_scale)
    if lg_bgr is None:
        return False
    return match_masked_template_in_slot(slot_bgr, lg_bgr, lg_mask) >= threshold


def _check_single_slot_occupied(detect_box, ui_scale=1.0):
    """Fast single-slot screenshot check."""
    dx1, dy1, dx2, dy2 = detect_box
    cx = (dx1 + dx2) // 2
    cy = (dy1 + dy2) // 2
    hw = max(10, int(round(20 * ui_scale)))
    hh = max(9, int(round(18 * ui_scale)))
    shot = pyautogui.screenshot(region=(max(0, cx - hw), max(0, cy - hh), hw * 2, hh * 2))
    bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return slot_is_occupied(bgr, ui_scale=ui_scale)


# ---------------------------------------------------------------------------
# XP Counter Bar & Floating Firemaking XP Drop Detection
# ---------------------------------------------------------------------------

def locate_xp_counter_bar(screen_bgr, ui_scale=1.0, threshold=0.78):
    """
    Locate the OSRS XP Total Counter bar across the top of the screen using `images/xp_total_icon.png`
    (the 3-color red/green/blue skill bars icon).
    Works regardless of whether the XP bar is positioned top-left, top-center, or top-right beside the minimap!

    Returns dict or None:
      {
        "icon_box": (x1, y1, x2, y2),
        "digits_box": (dx1, dy1, dx2, dy2),     # The white total-XP number inside the XP bar (e.g. '2,168')
        "drop_column": (cx1, cy1, cx2, cy2),    # The vertical column directly beneath the XP bar where XP drops float up
        "score": float,
      }
    """
    tmpl_bgr, _ = _load_rgba_template(XP_TOTAL_ICON_PATH, ui_scale=ui_scale)
    if tmpl_bgr is None or screen_bgr is None or screen_bgr.size == 0:
        return None

    sh, sw = screen_bgr.shape[:2]
    search_h = min(sh, max(120, int(round(150 * ui_scale))))
    top_strip = screen_bgr[:search_h, :]
    th, tw = tmpl_bgr.shape[:2]
    if top_strip.shape[0] < th or top_strip.shape[1] < tw:
        return None

    res = cv2.matchTemplate(top_strip, tmpl_bgr, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < threshold:
        return None

    ix, iy = int(max_loc[0]), int(max_loc[1])
    s = float(ui_scale)

    # At 1.0x scale: icon is at (1271, 25) 34x33; white XP digits are at dx=+65..+178, dy=+4..+30
    digits_box = (
        max(0, ix + int(round(62 * s))),
        max(0, iy + int(round(2 * s))),
        min(sw, ix + int(round(182 * s))),
        min(sh, iy + int(round(32 * s))),
    )
    # Floating XP drops rise directly below the XP bar (fm icon appeared at dx=+131, dy=+233)
    drop_column = (
        max(0, ix - int(round(10 * s))),
        min(sh - 20, iy + int(round(36 * s))),
        min(sw, ix + int(round(215 * s))),
        min(sh, iy + int(round(340 * s))),
    )
    return {
        "icon_box": (ix, iy, ix + tw, iy + th),
        "digits_box": digits_box,
        "drop_column": drop_column,
        "score": float(max_val),
    }


def _snapshot_xp_digits_white_mask(digits_box):
    """Capture crisp white digit pixels (R,G,B > 195) inside the XP counter bar."""
    x1, y1, x2, y2 = digits_box
    w = max(4, x2 - x1)
    h = max(4, y2 - y1)
    shot = pyautogui.screenshot(region=(x1, y1, w, h))
    bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return (bgr[:, :, 0] > 195) & (bgr[:, :, 1] > 195) & (bgr[:, :, 2] > 195)


def detect_fm_xp_icon_in_box(screen_or_box, ui_scale=1.0, threshold=0.76, is_bgr=False):
    """
    Search for the floating Firemaking XP drop icon (`images/fm_xp_icon.png`) inside either
    a provided BGR patch (`is_bgr=True`) or a screen region box `(x1, y1, x2, y2)`.
    Returns (score, rel_x, rel_y) if found, else None.
    """
    fm_bgr, fm_mask = _load_rgba_template(FM_XP_ICON_PATH, ui_scale=ui_scale)
    if fm_bgr is None:
        return None

    if is_bgr:
        roi = screen_or_box
    else:
        x1, y1, x2, y2 = screen_or_box
        w = max(4, x2 - x1)
        h = max(4, y2 - y1)
        shot = pyautogui.screenshot(region=(x1, y1, w, h))
        roi = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    if roi is None or roi.shape[0] < fm_bgr.shape[0] or roi.shape[1] < fm_bgr.shape[1]:
        return None

    res = cv2.matchTemplate(roi, fm_bgr, cv2.TM_CCOEFF_NORMED, mask=fm_mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) >= threshold:
        return float(max_val), int(max_loc[0]), int(max_loc[1])
    return None


def _get_fallback_xp_drop_boxes(screen_w, screen_h, panel_left, ui_scale=1.0):
    """
    If the XP total bar isn't toggled on, return fallback search boxes where RuneLite draws
    floating XP drops (both top-left of viewport and top-right beside the minimap).
    """
    s = float(ui_scale)
    boxes = [
        # Top-right of 3D viewport (immediately left of minimap / XP orb — default RuneLite location)
        (
            max(0, int(panel_left) - int(round(220 * s))),
            int(round(40 * s)),
            min(screen_w, int(panel_left) + int(round(90 * s))),
            min(screen_h, int(round(370 * s))),
        ),
        # Top-left of viewport (if user moved XP drops to Top-Left in OSRS XP drop settings)
        (
            0,
            int(round(20 * s)),
            min(screen_w, int(round(460 * s))),
            min(screen_h, int(round(370 * s))),
        ),
    ]
    return boxes


# ---------------------------------------------------------------------------
# Chatbox Message Detection ("The fire catches and the logs begin to burn." + Level-Up)
# ---------------------------------------------------------------------------

def locate_chatbox_bounds(screen_bgr):
    """
    Dynamically locate the bottom-left OSRS chatbox parchment area.
    Returns dict:
      {
        "box": (cx1, cy1, cx2, cy2),
        "bottom_line_box": (bx1, by1, bx2, by2),
        "width": cw,
      }
    or None if chatbox parchment is not visible (e.g. hidden/transparent chatbox).
    """
    if screen_bgr is None or screen_bgr.size == 0:
        return None
    sh, sw = screen_bgr.shape[:2]
    ry1 = max(0, int(round(sh * 0.65)))
    ry2 = max(ry1 + 40, sh - 25)
    rx2 = min(sw, max(450, int(round(sw * 0.48))))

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

    best_i = max(range(1, num), key=lambda i: stats[i][4])
    px, py, pw, ph, area = stats[best_i]
    if pw < 300 or ph < 90 or area < 25000:
        return None

    cx1 = int(px)
    cy1 = int(ry1 + py)
    cx2 = int(px + pw)
    cy2 = int(ry1 + py + ph)

    # Bottom-most game message line sits at 86%..99% of the normal chatbox parchment height
    # (excluding the scrollbar on the right ~24px)
    bx1 = cx1 + 2
    bx2 = max(bx1 + 100, cx2 - 24)
    by1 = cy1 + int(round(ph * 0.86))
    by2 = min(sh, cy2)

    return {
        "box": (cx1, cy1, cx2, cy2),
        "bottom_line_box": (bx1, by1, bx2, by2),
        "width": int(pw),
    }


def _inspect_chatbox_patch(chat_bgr, bottom_rel_y1, bottom_rel_y2, chat_width):
    """
    Inspect a captured chatbox parchment image for:
      - `bottom_ink_mask`: dark ink mask (gray < 95) on the newest bottom message line
      - `line_width_ratio`: horizontal ink span / chatbox width
      - `line_ink_px`: total dark ink pixels on the bottom line
      - `line_blue_px`: blue pixels on the bottom line (public chat filter)
      - `total_blue_px`: blue dialogue pixels across the chatbox (level-up detector)
    """
    blue_all = (chat_bgr[:, :, 0] > 140) & (chat_bgr[:, :, 1] < 45) & (chat_bgr[:, :, 2] < 45)
    total_blue_px = int(np.count_nonzero(blue_all))

    bh, bw = chat_bgr.shape[:2]
    y1 = max(0, min(bh - 2, bottom_rel_y1))
    y2 = max(y1 + 2, min(bh, bottom_rel_y2))
    x2 = max(20, bw - 24)
    line_bgr = chat_bgr[y1:y2, 2:x2]

    line_gray = cv2.cvtColor(line_bgr, cv2.COLOR_BGR2GRAY)
    bottom_ink_mask = line_gray < 95
    line_blue = (line_bgr[:, :, 0] > 140) & (line_bgr[:, :, 1] < 45) & (line_bgr[:, :, 2] < 45)
    line_blue_px = int(np.count_nonzero(line_blue))
    line_ink_px = int(np.count_nonzero(bottom_ink_mask))

    xs = np.where(bottom_ink_mask.any(axis=0))[0]
    if len(xs) >= 2 and chat_width > 0:
        line_width_ratio = float(xs.max() - xs.min()) / float(chat_width)
    else:
        line_width_ratio = 0.0

    return {
        "bottom_ink_mask": bottom_ink_mask,
        "line_width_ratio": line_width_ratio,
        "line_ink_px": line_ink_px,
        "line_blue_px": line_blue_px,
        "total_blue_px": total_blue_px,
    }


def _snapshot_chatbox_fire_state(chat_info):
    """Capture the chatbox region in one tiny screenshot and inspect bottom line + level-up blue pixels."""
    if chat_info is None:
        return None
    cx1, cy1, cx2, cy2 = chat_info["box"]
    _, by1, _, by2 = chat_info["bottom_line_box"]
    shot = pyautogui.screenshot(region=(cx1, cy1, max(4, cx2 - cx1), max(4, cy2 - cy1)))
    chat_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return _inspect_chatbox_patch(chat_bgr, by1 - cy1, by2 - cy1, chat_info["width"])


# ---------------------------------------------------------------------------
# Angle-Invariant Tree Canopy Detection & Open Grass Detection
# ---------------------------------------------------------------------------

def _build_viewport_ui_mask(sh, sw, panel_left, tile_box=None):
    """Return a uint8 mask (255 = valid 3D game viewport, 0 = UI/HUD/player excluded)."""
    mask = np.full((sh, sw), 255, dtype=np.uint8)
    # Right side panel / minimap / world hopper
    right_cut = max(400, min(sw, int(panel_left)))
    mask[:, right_cut:] = 0
    # Bottom-left chatbox
    chat_top = int(round(sh * 0.76))
    chat_right = int(round(sw * 0.37))
    mask[chat_top:, :chat_right] = 0
    # Top-left HUD overlay / status icons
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
    Camera-angle and zoom-invariant detector for standing leafy trees (Normal, Oak, Willow, Yew, etc.).

    Works at ALL camera rotations (North/South/East/West) and zoom levels:
      - Shaded tree canopies (facing North): H~35, S~125, V~51, V_std~9, frac(V<=76)~0.99
      - Sun-lit tree canopies (facing South): H~35, S~125, V~82, V_std~16, frac(V<=76)~0.25..0.55
      - Smooth grass & tree shadows: H~39..46, V_std~1.7..4.0 -> 100% rejected
      - Wheat-field fence edges: frac(V<=76) <= 0.05 -> 100% rejected
      - Tree stumps: warm brown-orange H~20 -> never enters mask
      - Small decorative bushes: fail min_radius check

    Returns a list of dicts sorted by `dist_tiles` ascending.
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) / 2.0
    pcy = (ty1 + ty2) / 2.0
    tw = max(24, tx2 - tx1)
    th = max(24, ty2 - ty1)

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Angle-invariant forest-olive canopy mask (covers both shaded V~50 and sunlit V~90 sides)
    canopy_mask = ((H >= 25) & (H <= 38) & (S >= 95) & (V >= 12) & (V <= 104)).astype(np.uint8) * 255
    vp_mask = _build_viewport_ui_mask(sh, sw, panel_left, tile_box=tile_box)
    canopy_mask = cv2.bitwise_and(canopy_mask, vp_mask)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    clean = cv2.morphologyEx(canopy_mask, cv2.MORPH_OPEN, k_open)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)

    dist_tf = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist_tf, (13, 13), 0)

    # Scale canopy radius threshold with player tile size so zoomed-out cameras still detect every tree
    min_radius = max(16.0, 0.38 * min(tw, th))
    dil_k = max(25, int(round(min(tw, th) * 0.90)) | 1)
    dilated = cv2.dilate(dist_smooth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))

    peaks_mask = (dist_smooth >= min_radius) & (dist_smooth == dilated)
    num, _, _, centroids = cv2.connectedComponentsWithStats(peaks_mask.astype(np.uint8))

    now = time.time()
    active_blacklist = [(bx, by) for (bx, by, exp) in (blacklist or []) if exp > now]
    bl_radius_px = max(32.0, 0.75 * min(tw, th))

    trees = []
    for i in range(1, num):
        cx = int(round(centroids[i][0]))
        cy = int(round(centroids[i][1]))
        if cx < 35 or cy < 35 or cx > panel_left - 25 or cy > sh - 35:
            continue

        rad = float(dist_tf[cy, cx])
        rchk = max(10, int(round(rad * 0.60)))
        patch_v = V[max(0, cy - rchk):min(sh, cy + rchk), max(0, cx - rchk):min(sw, cx + rchk)].astype(np.float32)
        patch_h = H[max(0, cy - rchk):min(sh, cy + rchk), max(0, cx - rchk):min(sw, cx + rchk)].astype(np.float32)
        patch_s = S[max(0, cy - rchk):min(sh, cy + rchk), max(0, cx - rchk):min(sw, cx + rchk)].astype(np.float32)
        if patch_v.size == 0:
            continue

        v_std = float(patch_v.std())
        h_med = float(np.median(patch_h))
        s_med = float(np.median(patch_s))
        frac76 = float(np.mean(patch_v <= 76))

        # Reject smooth grass/shadows (v_std < 6.5 or h_med > 38.5) AND bright grass/wheat-fence edges (frac76 < 0.22)
        if v_std < 6.5 or h_med > 38.5 or s_med < 105 or frac76 < 0.22:
            continue

        if any(np.hypot(cx - bx, cy - by) < bl_radius_px for bx, by in active_blacklist):
            continue

        # Aim slightly below canopy center (+15% radius) so clicks land squarely on foliage/upper trunk
        click_y = min(sh - 30, int(round(cy + 0.15 * rad)))
        hw = max(7, int(round(rad * 0.26)))
        hh = max(7, int(round(rad * 0.26)))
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
    return int(np.count_nonzero(flame)) >= 30


def find_open_grass_tile(screen_bgr, tile_box, panel_left=1400, prefer_east=False):
    """
    Find a clear, walkable open grass tile ~1.5..3.5 tiles away from the player's cyan tile.
    Used during firemaking when a tile is blocked / already has a fire, or to walk back toward trees.
    Returns click_box (x1, y1, x2, y2) or None.
    """
    sh, sw = screen_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = tile_box
    pcx = (tx1 + tx2) / 2.0
    pcy = (ty1 + ty2) / 2.0
    tw = max(24, tx2 - tx1)
    th = max(24, ty2 - ty1)

    hsv = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    vp_mask = _build_viewport_ui_mask(sh, sw, panel_left, tile_box=tile_box)

    open_grass = (
        (H >= 30) & (H <= 48)
        & (S >= 75) & (S <= 155)
        & (V >= 82) & (V <= 142)
    ).astype(np.uint8)
    open_grass = cv2.bitwise_and(open_grass, (vp_mask > 0).astype(np.uint8))

    if prefer_east:
        offsets = [
            (3.0, 0.0), (2.5, -1.0), (2.5, 1.0), (2.0, 0.0),
            (3.5, -1.0), (3.5, 1.0), (1.5, -1.5), (1.5, 1.5),
        ]
    else:
        offsets = [
            (0.0, -1.8), (0.0, 1.8), (1.8, -1.2), (1.8, 1.2),
            (2.2, 0.0), (-1.8, -1.5), (-1.8, 1.5), (0.0, -2.8), (0.0, 2.8),
        ]
        random.shuffle(offsets[:4])

    half_w = max(12, int(round(tw * 0.36)))
    half_h = max(12, int(round(th * 0.36)))

    best_box = None
    best_frac = 0.62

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
            ch = max(7, int(round(tw * 0.14)))
            cv_h = max(7, int(round(th * 0.14)))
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
    tile = locate_player_tile(screen_bgr, panel_left=panel_left)
    if tile is not None:
        return tile, True
    if last_tile_box is not None:
        return last_tile_box, False
    sh, _ = screen_bgr.shape[:2]
    cx = max(200, int(panel_left) // 2)
    cy = sh // 2
    return (cx - 32, cy - 28, cx + 32, cy + 28), False


# ---------------------------------------------------------------------------
# Firemaking Phase (XP-Drop Synchronized)
# ---------------------------------------------------------------------------

def _wait_for_firemaking_xp_drop(
    xp_bar_info,
    prev_digits_mask,
    drop_boxes,
    chat_info=None,
    prev_chat_state=None,
    prev_icon_y=None,
    ui_scale=1.0,
    max_wait=30.0,
):
    """
    Wait STRICTLY until the fire actually catches (proving the log on the ground burned!).
    Never treats slot emptiness as completion — Phase 1 already confirmed the log dropped onto the ground;
    Phase 2 waits as long as needed (up to `max_wait`, e.g. 30s for slow Level 1-5 rolls).

    Detects ANY of these 3 independent confirmation signals:
      1. XP counter bar white digits changing (e.g. '2,168' -> '2,208') for 2 consecutive checks.
      2. A NEW floating Firemaking XP icon (`images/fm_xp_icon.png`) appearing in the XP drop region.
      3. Chatbox confirmation:
         - Bottom game message updates to "The fire catches and the logs begin to burn."
           (pure-black game line spanning 42%..62% of chatbox width, rejecting shorter
           "You attempt to light the logs." ~33% and wider "[Why Lag]..." ~80%), OR
         - Firemaking Level-Up dialogue appears (blue dialogue text >= 100 px).

    Returns (got_confirm: bool, reason: str).
    """
    start = time.time()
    digits_box = xp_bar_info["digits_box"] if xp_bar_info is not None else None
    icon_absent_frames = 0 if prev_icon_y is not None else 2
    digits_changed_streak = 0
    chat_burn_streak = 0
    min_burn_ink = max(350, int(round(720 * (float(ui_scale) ** 2))))
    prev_blue_px = prev_chat_state["total_blue_px"] if prev_chat_state is not None else 0

    while running and (time.time() - start) < max_wait:
        elapsed = time.time() - start

        # Signal 1: XP counter bar white digits changed (0 background bleed; 100% immune to scenery)
        if digits_box is not None and prev_digits_mask is not None:
            cur_mask = _snapshot_xp_digits_white_mask(digits_box)
            if cur_mask.shape == prev_digits_mask.shape:
                diff_px = int(np.count_nonzero(cur_mask != prev_digits_mask))
                if diff_px >= 6:
                    digits_changed_streak += 1
                    if digits_changed_streak >= 2:
                        return True, f"xp_bar_changed (diff={diff_px}px, {elapsed:.2f}s)"
                else:
                    digits_changed_streak = 0

        # Signal 2: Floating Firemaking XP drop icon (`[fire] XX`)
        found_y = None
        for box in drop_boxes:
            m = detect_fm_xp_icon_in_box(box, ui_scale=ui_scale, threshold=0.76)
            if m is not None:
                found_y = m[2]
                break

        if found_y is None:
            icon_absent_frames += 1
            if icon_absent_frames >= 2:
                prev_icon_y = None
        else:
            icon_absent_frames = 0
            # Fresh icon if previous icon had already cleared, OR a new lower icon spawned (drops float upward: new_y > prev_y)
            if prev_icon_y is None or found_y > prev_icon_y + 18:
                return True, f"fm_xp_icon (y={found_y}, {elapsed:.2f}s)"
            prev_icon_y = found_y

        # Signal 3: Chatbox message ("The fire catches and the logs begin to burn.") or Level-Up dialogue
        if chat_info is not None and prev_chat_state is not None:
            cur_chat = _snapshot_chatbox_fire_state(chat_info)
            if cur_chat is not None:
                # 3A: Firemaking Level-Up dialogue popped up -> fire definitely caught!
                if cur_chat["total_blue_px"] >= 100 and prev_blue_px < 60:
                    return True, f"chat_levelup (blue={cur_chat['total_blue_px']}px, {elapsed:.2f}s)"

                # 3B: "The fire catches and the logs begin to burn." printed on bottom line
                prev_ink = prev_chat_state["bottom_ink_mask"]
                cur_ink = cur_chat["bottom_ink_mask"]
                if cur_ink.shape == prev_ink.shape:
                    ink_diff = int(np.count_nonzero(cur_ink != prev_ink))
                    w_ratio = cur_chat["line_width_ratio"]
                    if (
                        ink_diff >= 120
                        and cur_chat["line_blue_px"] <= 8
                        and 0.42 <= w_ratio <= 0.62
                        and cur_chat["line_ink_px"] >= min_burn_ink
                    ):
                        chat_burn_streak += 1
                        if chat_burn_streak >= 2:
                            return (
                                True,
                                f"chat_fire_caught (w={w_ratio:.2%}, ink={cur_chat['line_ink_px']}, {elapsed:.2f}s)",
                            )
                    else:
                        chat_burn_streak = 0

        time.sleep(0.08)

    return False, "timeout"


def burn_inventory_logs(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    locked_slots,
    last_tile_box,
    ensure_inv_open_fn=None,
):
    """
    Two-Phase XP-Drop + Chatbox Synchronized Firemaking:
      1. Ensures the Inventory tab is open (auto-switches back if user clicked Skills/Prayer/etc.).
      2. Locates Tinderbox dynamically via masked RGBA template matching.
      3. Locates the OSRS XP Counter Bar (if visible), floating XP drop region(s), and Chatbox.
      4. For each burnable log slot:
         - Ensures Inventory tab is still open before clicking Tinderbox -> Log.
         - Phase 1 (<= 1.25s): Confirms the log slot emptied (log dropped onto the ground).
           If the slot is STILL occupied after 1.25s, the tile is blocked ("You can't light a fire here.")
           -> immediately steps to an open grass tile and retries!
         - Phase 2 (<= 30s): Waits STRICTLY for fire confirmation (XP bar change, floating Firemaking
           XP icon, chatbox "The fire catches and the logs begin to burn.", or Level-Up dialogue).
         - Waits ~1 OSRS tick (0.55-0.75s) AFTER confirmation before lighting the next log.
      Returns (fires_lit, updated_last_tile_box).
    """
    global status_text
    ui_scale = get_ui_scale_fn()
    panel_left = get_panel_left_fn()

    # Always switch back to Inventory tab before scanning for Tinderbox & logs!
    if ensure_inv_open_fn is not None and not ensure_inv_open_fn():
        status_text = "OPEN INV TAB!"
        print("[AutoWoodcut] Could not switch back to Inventory tab before Firemaking.")
        return 0, last_tile_box

    shot0 = pyautogui.screenshot()
    scr0 = cv2.cvtColor(np.array(shot0), cv2.COLOR_RGB2BGR)
    sh, sw = scr0.shape[:2]

    inv_state = capture_inventory_state(get_slots_fn, ui_scale=ui_scale, screen_bgr=scr0)
    tb_match = find_tinderbox_slot(inv_state, ui_scale=ui_scale)
    if tb_match is None:
        status_text = "NO TINDERBOX!"
        print("[AutoWoodcut] Inventory full, but could not find Tinderbox in inventory! Make sure a Tinderbox is visible.")
        return 0, last_tile_box

    tb_rc, tb_click_box, tb_score = tb_match

    # Locate XP counter bar & floating XP drop search boxes once at start of Firemaking phase
    xp_bar_info = locate_xp_counter_bar(scr0, ui_scale=ui_scale)
    if xp_bar_info is not None:
        drop_boxes = [xp_bar_info["drop_column"]]
        print(
            f"[AutoWoodcut] Starting Firemaking! Tinderbox={tb_rc} (conf={tb_score:.3f}), "
            f"XP bar anchored at {xp_bar_info['icon_box']} (conf={xp_bar_info['score']:.3f})"
        )
    else:
        drop_boxes = _get_fallback_xp_drop_boxes(sw, sh, panel_left, ui_scale=ui_scale)
        print(
            f"[AutoWoodcut] Starting Firemaking! Tinderbox={tb_rc} (conf={tb_score:.3f}), "
            "XP counter bar hidden -> watching floating Firemaking XP icon regions."
        )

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

    # Locate chatbox parchment bounds (normal chatbox, height ~150..178px; refreshed after Phase 1 if a level-up banner was up)
    chat_info = locate_chatbox_bounds(scr0)
    if chat_info is not None:
        cb_h = chat_info["box"][3] - chat_info["box"][1]
        if cb_h > int(round(178 * ui_scale)):
            # Level-up dialogue was currently covering chatbox; will re-anchor once dismissed after first click
            chat_info = None
        else:
            print(f"[AutoWoodcut] Chatbox anchored at {chat_info['box']} for fire-caught & level-up message detection.")

    fires_lit = 0
    consecutive_fails = 0
    total_logs = len(log_slots)

    for rc, detect_box, log_click_box in log_slots:
        if not running:
            break

        if ensure_inv_open_fn is not None:
            ensure_inv_open_fn()

        if not _check_single_slot_occupied(detect_box, ui_scale=ui_scale):
            continue

        status_text = f"FIRE {fires_lit + 1}/{total_logs}"
        burned = False

        for attempt in range(3):
            if not running:
                break

            # Step to a clear open grass tile on retry (or if starting on top of an active fire)
            if attempt > 0:
                status_text = "MOVE CLEAR TILE"
                shot = pyautogui.screenshot()
                scr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
                tile_box, found_fresh = _get_player_tile_with_fallback(scr, panel_left, last_tile_box)
                if found_fresh:
                    last_tile_box = tile_box
                grass_box = find_open_grass_tile(scr, tile_box, panel_left=panel_left, prefer_east=False)
                if grass_box is not None:
                    print(f"[AutoWoodcut] Blocked tile on {rc} (attempt {attempt}) -> stepping to open grass {grass_box}")
                    click_fn(grass_box)
                    time.sleep(random.uniform(1.0, 1.3))
                else:
                    time.sleep(random.uniform(0.4, 0.6))
            elif fires_lit == 0:
                tile_box, found_fresh = _get_player_tile_with_fallback(scr0, panel_left, last_tile_box)
                if found_fresh:
                    last_tile_box = tile_box
                if _tile_has_active_fire(scr0, tile_box):
                    grass_box = find_open_grass_tile(scr0, tile_box, panel_left=panel_left, prefer_east=False)
                    if grass_box is not None:
                        click_fn(grass_box)
                        time.sleep(random.uniform(1.0, 1.25))

            # Snapshot XP bar digits & any still-floating FM XP icon BEFORE clicking Tinderbox -> Log
            prev_digits_mask = (
                _snapshot_xp_digits_white_mask(xp_bar_info["digits_box"])
                if xp_bar_info is not None
                else None
            )
            prev_icon_y = None
            for box in drop_boxes:
                m = detect_fm_xp_icon_in_box(box, ui_scale=ui_scale, threshold=0.76)
                if m is not None:
                    prev_icon_y = m[2]
                    break

            # Ensure Inventory tab is active right before clicking Tinderbox -> Log
            if ensure_inv_open_fn is not None:
                ensure_inv_open_fn()

            # Click Tinderbox -> Click Log
            status_text = f"FIRE {fires_lit + 1}/{total_logs}"
            click_fn(tb_click_box)
            time.sleep(random.uniform(0.14, 0.22))
            if not running:
                break
            click_fn(log_click_box)

            # Phase 1: Confirm the log actually left the inventory slot (dropped on ground to start lighting).
            # If the slot is STILL occupied after ~1.25s, the tile is blocked ("You can't light a fire here.")
            # -> retry immediately after stepping to clear grass (no 9-second stall!).
            drop_start = time.time()
            log_dropped = False
            while running and (time.time() - drop_start) < 1.25:
                time.sleep(0.10)
                if not _check_single_slot_occupied(detect_box, ui_scale=ui_scale):
                    log_dropped = True
                    break

            if not log_dropped:
                print(f"[AutoWoodcut] Slot {rc} stayed occupied after click (blocked tile / missed click) -> moving & retrying.")
                continue

            # Phase 2: Log is on the ground and lighting is in progress -> wait STRICTLY for confirmation:
            #   - XP bar digits change, OR
            #   - Floating Firemaking XP icon (`[fire] XX`), OR
            #   - Chatbox message "The fire catches and the logs begin to burn." / Level-Up dialogue!
            # Snapshot chatbox bottom line right after "You attempt to light the logs." appears (~0.15s after drop)
            if chat_info is None:
                cb_shot = pyautogui.screenshot()
                cb_scr = cv2.cvtColor(np.array(cb_shot), cv2.COLOR_RGB2BGR)
                cand_chat = locate_chatbox_bounds(cb_scr)
                if cand_chat is not None and (cand_chat["box"][3] - cand_chat["box"][1]) <= int(round(178 * ui_scale)):
                    chat_info = cand_chat
            prev_chat_state = _snapshot_chatbox_fire_state(chat_info) if chat_info is not None else None

            status_text = f"WAIT FIRE {fires_lit + 1}/{total_logs}"
            got_xp, reason = _wait_for_firemaking_xp_drop(
                xp_bar_info=xp_bar_info,
                prev_digits_mask=prev_digits_mask,
                drop_boxes=drop_boxes,
                chat_info=chat_info,
                prev_chat_state=prev_chat_state,
                prev_icon_y=prev_icon_y,
                ui_scale=ui_scale,
                max_wait=30.0,
            )

            if got_xp:
                burned = True
                fires_lit += 1
                consecutive_fails = 0
                print(f"[AutoWoodcut] Fire {fires_lit}/{total_logs} lit! ({reason})")
                # Wait ~1 OSRS tick (0.55-0.75s) so character finishes stepping 1 tile onto the next clear tile
                time.sleep(random.uniform(0.55, 0.75))
                break

            # 30s passed without seeing an XP drop (e.g. interrupted or XP UI completely disabled)
            print(f"[AutoWoodcut] No Firemaking XP drop seen after 30s for slot {rc} -> stepping clear & continuing.")
            break

        if not burned and running:
            consecutive_fails += 1
            print(f"[AutoWoodcut] Slot {rc} did not confirm XP drop (consecutive_fails={consecutive_fails}).")
            if consecutive_fails >= 3:
                print("[AutoWoodcut] Too many consecutive unconfirmed fires; exiting firemaking phase.")
                break

    print(f"[AutoWoodcut] Firemaking phase finished! Lit {fires_lit}/{total_logs} fires.")
    time.sleep(random.uniform(0.40, 0.60))
    return fires_lit, last_tile_box


# ---------------------------------------------------------------------------
# Main Woodcutting + Firemaking Loop
# ---------------------------------------------------------------------------

def autowoodcut_worker(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    is_inv_open_fn=None,
    ensure_inv_open_fn=None,
):
    """
    Main Woodcutting + Firemaking loop (toggled by F4):
      1. Ensures the Inventory tab is open and snapshots starting inventory:
         - Locks the Tinderbox (`images/tinderbox.png`) and all starting non-log gear/axes.
         - Leaves empty slots AND pre-existing logs (`images/logs.png`) unlocked for firemaking.
      2. Chops nearest standing leafy tree around the player's Cyan Tile (#00FFFF) at any camera angle:
         - If you switch to another side-panel tab mid-run, never misreads that tab as a full inventory,
           and automatically switches back to the Inventory tab between trees and before Firemaking.
      3. When inventory hits 28/28, runs XP-drop + chatbox synchronized Firemaking.
      4. Seamlessly returns to chopping once logs are burned!
    """
    global running, status_text
    status_text = "STARTING"
    ui_scale = get_ui_scale_fn()

    # Always make sure Inventory tab is open before initial slot/Tinderbox snapshot
    if ensure_inv_open_fn is not None:
        ensure_inv_open_fn()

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
    blacklist = []
    just_finished_firemaking = False
    empty_tree_scans = 0

    while running:
        try:
            ui_scale = get_ui_scale_fn()
            panel_left = get_panel_left_fn()

            # Always switch back to Inventory tab before checking fullness / starting the next tree
            if ensure_inv_open_fn is not None and not ensure_inv_open_fn():
                status_text = "OPEN INV TAB"
                time.sleep(0.30)
                continue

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
                    ensure_inv_open_fn=ensure_inv_open_fn,
                )
                just_finished_firemaking = fires_lit > 0
                empty_tree_scans = 0
                if not running:
                    break
                continue

            # Capture full screen to locate player cyan tile & nearby standing trees
            shot = pyautogui.screenshot()
            screen_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

            tile_box, found_fresh = _get_player_tile_with_fallback(screen_bgr, panel_left, last_tile_box)
            if found_fresh:
                last_tile_box = tile_box

            # Prune expired blacklist entries
            now = time.time()
            blacklist = [(bx, by, exp) for (bx, by, exp) in blacklist if exp > now]

            trees = detect_standing_trees(screen_bgr, tile_box, panel_left=panel_left, blacklist=blacklist)

            # Never hang if blacklist temporarily excluded the only visible trees
            if not trees and blacklist:
                blacklist.clear()
                trees = detect_standing_trees(screen_bgr, tile_box, panel_left=panel_left, blacklist=None)

            if not trees:
                empty_tree_scans += 1
                if just_finished_firemaking or empty_tree_scans >= 3:
                    grass_box = find_open_grass_tile(
                        screen_bgr, tile_box, panel_left=panel_left, prefer_east=just_finished_firemaking
                    )
                    if grass_box is not None:
                        status_text = "WALK TO TREES"
                        print("[AutoWoodcut] No trees in view -> stepping to open grass to find trees.")
                        click_fn(grass_box)
                        just_finished_firemaking = False
                        empty_tree_scans = 0
                        time.sleep(random.uniform(1.2, 1.6))
                        continue

                status_text = "WAIT TREES"
                time.sleep(0.35)
                continue

            empty_tree_scans = 0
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

            # Monitor chopping with strict anti-hang timeouts
            chop_start = time.time()
            last_progress_time = chop_start
            gained_any_log = False
            last_occ = occupied_count

            # Initial walk + chop timeout (proportional to distance, capped tightly so unreachable trees never stall)
            initial_timeout = min(8.5, max(4.8, 3.2 + target["dist_tiles"] * 0.50))
            # Hard wall-clock cap for any single tree interaction (prevents infinite loops even if inventory flickers)
            hard_max_cycle = 22.0
            time.sleep(random.uniform(0.60, 0.80))

            while running:
                now = time.time()
                if (now - chop_start) >= hard_max_cycle:
                    break

                # If user temporarily switched to another side-panel tab mid-chop, don't misread
                # Skills/Prayer/Magic icons as inventory slots (will auto-switch back between trees!)
                if is_inv_open_fn is not None and not is_inv_open_fn():
                    if (now - last_progress_time) >= (3.2 if gained_any_log else initial_timeout):
                        break
                    time.sleep(0.22)
                    continue

                inv_poll = capture_inventory_state(get_slots_fn, ui_scale=ui_scale)
                cur_occ = sum(1 for info in inv_poll.values() if info["occupied"])

                # 1. Inventory just filled up -> switch immediately to Firemaking!
                if cur_occ >= 28:
                    print("[AutoWoodcut] Inventory reached 28/28! Switching to Firemaking...")
                    break

                # 2. Gained a log!
                if cur_occ > last_occ:
                    last_occ = cur_occ
                    gained_any_log = True
                    last_progress_time = now
                    status_text = f"CHOP ({cur_occ}/28)"

                    # Check if a standing tree is still immediately adjacent (<= 2.0 tiles) for multi-log trees
                    # (Oak/Willow/Yew); normal 1-log trees turn into stumps immediately so we advance right away!
                    time.sleep(random.uniform(0.22, 0.34))
                    chk_shot = pyautogui.screenshot()
                    chk_bgr = cv2.cvtColor(np.array(chk_shot), cv2.COLOR_RGB2BGR)
                    chk_tile, found_fresh = _get_player_tile_with_fallback(chk_bgr, panel_left, last_tile_box)
                    if found_fresh:
                        last_tile_box = chk_tile
                    nearby_trees = detect_standing_trees(chk_bgr, chk_tile, panel_left=panel_left)
                    if not any(t["dist_tiles"] <= 1.95 for t in nearby_trees):
                        break

                # 3. Tight idle timeout:
                #    - Before first log: `initial_timeout` (4.8..8.5s) -> blacklist briefly if unreachable
                #    - After a log: 3.2s max wait (multi-log trees drop logs fast; avoids stalling beside a neighbor tree!)
                elapsed_since_progress = now - last_progress_time
                timeout_limit = 3.2 if gained_any_log else initial_timeout
                if elapsed_since_progress >= timeout_limit:
                    if not gained_any_log:
                        blacklist.append((tx, ty, now + 10.0))
                        print(
                            f"[AutoWoodcut] No log after {elapsed_since_progress:.1f}s -> "
                            f"blacklisting ({tx},{ty}) for 10s & rescanning."
                        )
                    break

                time.sleep(0.18)

        except pyautogui.FailSafeException:
            print("[AutoWoodcut] PyAutoGUI fail-safe triggered (mouse in corner). Stopping.")
            running = False
            break
        except Exception as exc:
            print(f"[AutoWoodcut] Error in loop: {exc}")
            time.sleep(0.25)

    status_text = "OFF"
    print("[AutoWoodcut] Stopped.")


def toggle_autowoodcut(
    get_slots_fn,
    click_fn,
    get_panel_left_fn,
    get_ui_scale_fn,
    is_inv_open_fn=None,
    ensure_inv_open_fn=None,
):
    """Start or stop the F4 auto-woodcutting + firemaking worker thread."""
    global running, worker_thread, status_text
    if not running:
        running = True
        status_text = "STARTING"
        worker_thread = threading.Thread(
            target=autowoodcut_worker,
            args=(get_slots_fn, click_fn, get_panel_left_fn, get_ui_scale_fn, is_inv_open_fn, ensure_inv_open_fn),
            daemon=True,
        )
        worker_thread.start()
        print("[AutoWoodcut] STARTED! Press F4 again to stop.")
    else:
        running = False
        status_text = "OFF"
        print("[AutoWoodcut] Stopping...")
