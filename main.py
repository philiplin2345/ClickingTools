import keyboard
import pyautogui
import time
import random
import ctypes
import numpy as np
import cv2
import functools
import json
import os
from threading import Lock
import threading
import tkinter as tk
from tqdm import tqdm
import automine
import autowoodcut
import autofish
import bank_architect
from bank_architect import toggle_bank_architect

CONFIG_FILE = "areas_config.json"
ANCHORS_DIR = os.path.join("images", "anchors")

# Baseline reference origin (top-left of searching_areas["prayers"] / prot_mage at 1.0x scale)
BASELINE_ORIGIN = (1888, 1101)

# Previous area definitions remain the same (used as 1.0x reference baseline)
BASELINE_CLICKING_AREAS = {
    "inventory_tag": (1948, 874, 1976, 906),
    "last_inventory_spot": (2046, 1267, 2070, 1291),
    "prayer_tag": (2048, 874, 2076, 906),
    "magic_tag": (2097, 874, 2125, 906),
    "spec": (1931, 251, 1952, 272),
    "prot_mage": (1888, 1101, 1927, 1143),
    "prot_range": (1946, 1106, 1983, 1143),
    "prot_melee": (1998, 1099, 2044, 1145),
    "prot_item": (1829, 1045, 1877, 1091),
    "rigour": (1941, 1215, 1986, 1253),
    "augury": (1998, 1216, 2040, 1255),
    "piety": (1884, 1223, 1930, 1247),
    "ice_barrage": (1910, 1240, 1944, 1277),
    "blood_barrage": (1840, 1246, 1871, 1277),
    "sgs": "images/sgs.png",
    "rock1": (1363, 721, 1469, 817),
    "rock2": (1039, 463, 1159, 546),
    "rock3": (680, 756, 791, 854),
    "quick_prayers": (1886, 169, 1897, 182)
}

# Master prayer icon templates used during F10 / startup calibration to lock in exact prayer coordinates
PRAYER_TEMPLATES = {
    "prot_mage": "images/protect_from_mage.png",
    "prot_range": "images/protect_from_range.png",
    "prot_melee": "images/protect_from_melee.png",
    "prot_item": "images/protect_item.png",
    "rigour": "images/rigour.png",
    "augury": "images/augury.png",
    "piety": "images/piety.png",
}

# Master spell icon templates used during F10 / startup calibration to lock in exact spell coordinates
# Note: blood_barrage is always derived directly 1 column left of ice_barrage so it never false-matches shadow/smoke barrage
SPELL_TEMPLATES = {
    "ice_barrage": "images/ice_barrage.png",
}

# Special Attack minimap orb templates (unactive cyan, active glowing, no-spec-weapon grey)
SPEC_ORB_TEMPLATES = {
    "unactive": "images/spec_orb_unactive.png",
    "active": "images/spec_orb_active.png",
    "no_spec": "images/spec_orb_nospecweapon.png",
}
_spec_orb_calibrated = False
_last_spec_equip_time = None

GMAUL_TEMPLATE_PATH = "images/granite_maul.png"

# Combo-eat item templates (Hard food -> Saradomin brew -> Karambwan) with dose counts
COMBO_FOOD_TEMPLATES = {
    "hard_food": [
        ("shark", "images/shark.png", 1),
        ("anglerfish", "images/anglerfish.png", 1),
        ("blighted_manta_ray", "images/blighted_manta_ray.png", 1),
        ("blighted_anglerfish", "images/blighted_anglerfish.png", 1),
    ],
    "brew": [
        ("saradomin_brew_4", "images/saradomin_brew_4.png", 4),
        ("saradomin_brew_3", "images/saradomin_brew_3.png", 3),
        ("saradomin_brew_2", "images/saradomin_brew_2.png", 2),
        ("saradomin_brew_1", "images/saradomin_brew_1.png", 1),
    ],
    "karambwan": [
        ("karambwan", "images/karambwan.png", 1),
    ],
}

BASELINE_SEARCHING_AREAS = {
    "prayers": (1886, 1097, 2046, 1147),
    "prot_mage": (1886, 1099, 1929, 1145),
    "prot_range": (1944, 1104, 1985, 1145),
    "prot_melee": (1996, 1097, 2046, 1147),
    "prot_item": (1827, 1043, 1879, 1093),
    "rigour": (1939, 1213, 1988, 1255),
    "augury": (1996, 1214, 2042, 1257),
    "piety": (1882, 1221, 1932, 1249),
    "ice_barrage": (1906, 1236, 1948, 1281),
    "blood_barrage": (1836, 1242, 1875, 1281),
    "spec": (1918, 238, 1966, 286),
    "prayer_panel": (1820, 1035, 2055, 1265),
    "magic_panel": (1820, 920, 2110, 1290),
    "inventory_panel": (1842, 928, 2088, 1304),
    "inventory": (1835, 920, 2100, 1050),
    "hp_bar": (1800, 927, 1812, 1300),
    "alarm_patch": (1600, 920, 1640, 960)
}

# Reference templates and their top-left offset (dx, dy) from BASELINE_ORIGIN at 1.0x scale.
# Tab stones are listed FIRST because at least 2 of the 3 are always unselected/visible regardless of which tab is open.
ANCHOR_TEMPLATES = [
    ("prayer_tag", os.path.join(ANCHORS_DIR, "prayer_tag.png"), (160, -227)),
    ("inventory_tag", os.path.join(ANCHORS_DIR, "inventory_tag.png"), (60, -227)),
    ("magic_tag", os.path.join(ANCHORS_DIR, "magic_tag.png"), (209, -227)),
    ("prot_mage", "images/protect_from_mage.png", (0, 0)),
    ("prot_range", "images/protect_from_range.png", (58, 5)),
    ("prot_melee", "images/protect_from_melee.png", (110, -2)),
]

clicking_areas = dict(BASELINE_CLICKING_AREAS)
searching_areas = dict(BASELINE_SEARCHING_AREAS)
ui_scale = 1.0

areas_set1 = [
    (50, 50, 150, 150),
    (200, 200, 300, 300),
    (350, 350, 450, 450)
]

areas_set2 = [
    (500, 50, 600, 150),
    (650, 200, 750, 300),
    (800, 350, 900, 450)
]

areas_set3 = [
    (950, 50, 1050, 150),
    (1100, 200, 1200, 300),
    (1250, 350, 1350, 450)
]
pyautogui.PAUSE = 0.05
last_execution_time = 0
execution_lock = Lock()
MIN_DELAY = 0.2  # Minimum delay in seconds

clicking = False
click_count = 0
initial_point = None
click_thread = None
progress_bar = None

# Wilderness Player Alarm watcher state (toggled by F11)
alarm_watching = False
alarm_thread = None
ALARM_POLL_INTERVAL = 0.025  # 25ms (~40 Hz, ~24 checks per OSRS tick)
ALARM_COOLDOWN = 4.0         # Seconds to pause/disarm after triggering teleport

# Active barrage spell selected on Numpad 1 ('ice_barrage' by default, toggled to 'blood_barrage' via F12)
active_barrage_spell = "ice_barrage"

# Automatic opponent overhead prayer -> offensive style (Numpad 1/2/3) watcher state (toggled via '`')
current_equipped_style = "range"
auto_overhead_watching = False
auto_overhead_thread = None
OVERHEAD_POLL_INTERVAL = 0.12        # 120ms (~5 checks per OSRS tick)
AUTO_STYLE_SWITCH_COOLDOWN = 1.2     # Seconds to wait after an automatic style switch before switching again


def timing_decorator(func):
    @functools.wraps(func)  # Preserve the original function's metadata
    def wrapper(*args, **kwargs):
        start_time = time.time()  # Record the start time
        result = func(*args, **kwargs)  # Call the original function
        end_time = time.time()  # Record the end time
        execution_time = end_time - start_time  # Calculate execution time
        print(f"Function '{func.__name__}' executed in {execution_time:.4f} seconds.")
        return result  # Return the result of the function
    return wrapper


def throttle(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        global last_execution_time
        with execution_lock:
            current_time = time.time()
            time_since_last_execution = current_time - last_execution_time
            if time_since_last_execution < MIN_DELAY:
                time.sleep(MIN_DELAY - time_since_last_execution)
            result = func(*args, **kwargs)
            last_execution_time = time.time()
        return result
    return wrapper


def save_areas_config():
    """Save current clicking_areas, searching_areas, baseline_prayer_boxes, and ui_scale to a JSON file."""
    data = {
        "ui_scale": ui_scale,
        "clicking_areas": {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in clicking_areas.items()
        },
        "searching_areas": {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in searching_areas.items()
        },
        "baseline_prayer_boxes": {
            k: list(BASELINE_CLICKING_AREAS[k])
            for k in list(PRAYER_TEMPLATES) + list(SPELL_TEMPLATES)
            if isinstance(BASELINE_CLICKING_AREAS.get(k), tuple)
        }
    }
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        print(f"[Config] Saved calibrated areas to '{CONFIG_FILE}' (scale={ui_scale:.3f}).")
    except Exception as exc:
        print(f"[Config] Failed to save config: {exc}")


def load_areas_config():
    """Load persisted clicking_areas, searching_areas, and ui_scale from disk if available."""
    global clicking_areas, searching_areas, ui_scale
    if not os.path.exists(CONFIG_FILE):
        return False
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        ui_scale = float(data.get("ui_scale", 1.0))
        icon_keys = set(PRAYER_TEMPLATES) | set(SPELL_TEMPLATES)
        for k, v in data.get("clicking_areas", {}).items():
            # Ensure prayer/spell keys are always coordinate tuples even if loading an older config
            if k in icon_keys and not isinstance(v, (list, tuple)):
                continue
            clicking_areas[k] = tuple(v) if isinstance(v, list) else v
        for k, v in data.get("searching_areas", {}).items():
            searching_areas[k] = tuple(v) if isinstance(v, list) else v
        for k, v in data.get("baseline_prayer_boxes", {}).items():
            if k in icon_keys and isinstance(v, list) and len(v) == 4:
                BASELINE_CLICKING_AREAS[k] = tuple(v)
        # Always lock 'blood_barrage' directly 1 column (-72px center-to-center) left of 'ice_barrage'
        if isinstance(clicking_areas.get("ice_barrage"), tuple) and len(clicking_areas["ice_barrage"]) == 4:
            ix1, iy1, ix2, iy2 = clicking_areas["ice_barrage"]
            # ice_barrage.png (34x37) has 3px left & 7px top background padding; true 29x29 icon is at (+3..+32, +7..+36)
            icx = ix1 + 17.5 * ui_scale if (iy2 - iy1) >= int(round(34 * ui_scale)) else (ix1 + ix2) / 2.0
            icy = iy1 + 21.5 * ui_scale if (iy2 - iy1) >= int(round(34 * ui_scale)) else (iy1 + iy2) / 2.0
            bcx = icx - 72.0 * ui_scale
            bcy = icy
            r_half = max(6, int(round(10 * ui_scale)))
            clicking_areas["blood_barrage"] = (
                max(0, int(round(bcx - r_half))),
                max(0, int(round(bcy - r_half))),
                max(1, int(round(bcx + r_half))),
                max(1, int(round(bcy + r_half))),
            )
        if isinstance(BASELINE_CLICKING_AREAS.get("ice_barrage"), tuple):
            bix1, biy1, _, biy2 = BASELINE_CLICKING_AREAS["ice_barrage"]
            BASELINE_CLICKING_AREAS["blood_barrage"] = (bix1 - 69, biy1 + 7, bix1 - 40, biy1 + 36)
        print(f"[Config] Loaded calibrated areas from '{CONFIG_FILE}' (scale={ui_scale:.3f}).")
        return True
    except Exception as exc:
        print(f"[Config] Failed to load '{CONFIG_FILE}': {exc}")
        return False


def match_template_multiscale(screen_gray, template_gray, scales=None, threshold=0.78):
    """
    Search for template_gray in screen_gray across candidate scales.
    Returns (best_val, best_loc, best_scale, (matched_w, matched_h)) or None if below threshold.
    """
    if scales is None:
        # Check 1.0 first; if strong match, return immediately for speed
        scales = [1.0] + [round(s, 2) for s in np.linspace(0.6, 1.8, 25) if round(s, 2) != 1.0]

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

        resized = template_gray if s == 1.0 else cv2.resize(
            template_gray, (rw, rh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
        )
        res = cv2.matchTemplate(screen_gray, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if max_val > best_val:
            best_val = max_val
            best_loc = max_loc
            best_scale = s
            best_size = (rw, rh)
            # Early exit if 1.0x match is already very high confidence
            if s == 1.0 and best_val >= 0.88:
                break

    if best_val >= threshold and best_loc is not None:
        return best_val, best_loc, best_scale, best_size
    return None


def _derive_box(base_box, origin_x, origin_y, scale, screen_w, screen_h):
    """Compute a scaled bounding box (x1, y1, x2, y2) from BASELINE_ORIGIN."""
    bx1, by1, bx2, by2 = base_box
    ox, oy = BASELINE_ORIGIN
    x1 = int(round(origin_x + (bx1 - ox) * scale))
    y1 = int(round(origin_y + (by1 - oy) * scale))
    x2 = int(round(origin_x + (bx2 - ox) * scale))
    y2 = int(round(origin_y + (by2 - oy) * scale))

    x1 = max(0, min(x1, screen_w - 2))
    y1 = max(0, min(y1, screen_h - 2))
    x2 = max(x1 + 1, min(x2, screen_w - 1))
    y2 = max(y1 + 1, min(y2, screen_h - 1))
    return (x1, y1, x2, y2)


# In-memory template cache: (path, ui_scale, color_mode) -> np.ndarray
_template_cache = {}


def get_cached_template(image_path, color=False):
    """Load and cache grayscale (or BGR color) template image in memory so keypresses don't hit disk."""
    key = (image_path, ui_scale, bool(color))
    if key in _template_cache:
        return _template_cache[key]
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    template = cv2.imread(image_path, flag)
    if template is None:
        return None
    if ui_scale != 1.0 and not str(image_path).startswith(ANCHORS_DIR):
        th, tw = template.shape[:2]
        rw = max(4, int(round(tw * ui_scale)))
        rh = max(4, int(round(th * ui_scale)))
        template = cv2.resize(
            template, (rw, rh), interpolation=cv2.INTER_AREA if ui_scale < 1.0 else cv2.INTER_LINEAR
        )
    _template_cache[key] = template
    return template


def auto_trim_crop(crop_bgr, margin=1):
    """Trim uniform background borders around an icon crop, keeping a `margin`-pixel border."""
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr
    h, w = crop_bgr.shape[:2]
    bg = crop_bgr[0, 0].astype(np.int16)
    diff = np.abs(crop_bgr.astype(np.int16) - bg).max(axis=2)
    ys, xs = np.where(diff > 15)
    if len(xs) == 0 or len(ys) == 0:
        return crop_bgr
    x1 = max(0, int(xs.min()) - margin)
    y1 = max(0, int(ys.min()) - margin)
    x2 = min(w, int(xs.max()) + 1 + margin)
    y2 = min(h, int(ys.max()) + 1 + margin)
    return crop_bgr[y1:y2, x1:x2]


def _calibrate_spec_orb_from_screen(screen_gray, origin_x, origin_y, screen_w, screen_h):
    """
    Scan the minimap region above the side panel for spec_orb_unactive.png, spec_orb_active.png,
    or spec_orb_nospecweapon.png.
    Since the spec orb is attached to the top-right minimap (not the bottom-right side panel),
    scanning the vertical column above the side panel finds its exact position at any window height.
    """
    global _spec_orb_calibrated
    sx1 = max(0, int(round(origin_x - 160 * ui_scale)))
    sx2 = min(screen_w, int(round(origin_x + 300 * ui_scale)))
    sy1 = 0
    sy2 = max(120, min(screen_h, int(round(origin_y - 80 * ui_scale))))

    strip_gray = screen_gray[sy1:sy2, sx1:sx2]
    if strip_gray.size == 0:
        return False

    best_match = None
    for state_key, orb_path in SPEC_ORB_TEMPLATES.items():
        if not os.path.exists(orb_path):
            continue
        orb_tmpl = cv2.imread(orb_path, 0)
        if orb_tmpl is None:
            continue
        m = match_template_multiscale(strip_gray, orb_tmpl, scales=[ui_scale, 1.0], threshold=0.76)
        if m is not None and (best_match is None or m[0] > best_match[0]):
            best_match = (*m, state_key)

    if best_match is None:
        return False

    oval, oloc, _, (ow, oh), state_key = best_match
    abs_x1 = sx1 + oloc[0]
    abs_y1 = sy1 + oloc[1]
    abs_x2 = min(screen_w - 1, abs_x1 + ow)
    abs_y2 = min(screen_h - 1, abs_y1 + oh)

    # Inset click box slightly (+4px) so random clicks always land inside the circular orb
    inset_x = max(2, int(round(4 * ui_scale)))
    inset_y = max(2, int(round(4 * ui_scale)))
    clicking_areas["spec"] = (
        abs_x1 + inset_x,
        abs_y1 + inset_y,
        max(abs_x1 + inset_x + 2, abs_x2 - inset_x),
        max(abs_y1 + inset_y + 2, abs_y2 - inset_y),
    )
    pad = max(3, int(round(4 * ui_scale)))
    searching_areas["spec"] = (
        max(0, abs_x1 - pad),
        max(0, abs_y1 - pad),
        min(screen_w - 1, abs_x2 + pad),
        min(screen_h - 1, abs_y2 + pad),
    )
    _spec_orb_calibrated = True
    print(f"  -> Calibrated minimap 'spec' orb ({state_key}) click={clicking_areas['spec']} search={searching_areas['spec']} (conf={oval:.3f})")
    return True


@timing_decorator
def refresh_areas(open_prayer_tab=False):
    """
    Scan the full screen for reference icons (prayers or saved tab anchors),
    derive all clicking_areas and searching_areas using relative offsets,
    lock in constant (x1, y1, x2, y2) coordinates for all prayer & spell icons,
    crop updated anchor/prayer/spell templates, and persist them to CONFIG_FILE.
    """
    global clicking_areas, searching_areas, ui_scale

    print("\n[Refresh] Scanning screen for OSRS UI reference icons...")
    screenshot_pil = pyautogui.screenshot()
    screen_bgr = cv2.cvtColor(np.array(screenshot_pil), cv2.COLOR_RGB2BGR)
    screen_gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
    screen_h, screen_w = screen_gray.shape[:2]

    matched_anchors = {}
    fast_scales = [ui_scale] if ui_scale == 1.0 else [ui_scale, 1.0]

    # Pass 1: Fast check at [ui_scale, 1.0] using immutable 1.0x reference icons
    for name, path, offset in ANCHOR_TEMPLATES:
        # On startup (open_prayer_tab=False), once 2 tab stones match, skip checking prayer icons
        if not open_prayer_tab and len(matched_anchors) >= 2 and name in ("prot_mage", "prot_range", "prot_melee"):
            continue
        if not os.path.exists(path):
            continue
        tmpl = cv2.imread(path, 0)
        if tmpl is None:
            continue
        match = match_template_multiscale(screen_gray, tmpl, scales=fast_scales, threshold=0.80)
        if match is not None:
            val, loc, scale_est, size = match
            matched_anchors[name] = {
                "val": val,
                "loc": loc,
                "scale": scale_est,
                "size": size,
                "offset": offset,
            }
            print(f"  -> Matched '{name}' at {loc} (confidence={val:.3f}, scale={scale_est:.2f})")

    # Pass 2: Full 25-scale fallback only if Pass 1 found nothing (e.g. UI scale changed)
    if not matched_anchors:
        for name, path, offset in ANCHOR_TEMPLATES:
            if not os.path.exists(path):
                continue
            tmpl = cv2.imread(path, 0)
            if tmpl is None:
                continue
            match = match_template_multiscale(screen_gray, tmpl, threshold=0.80)
            if match is not None:
                val, loc, scale_est, size = match
                matched_anchors[name] = {
                    "val": val,
                    "loc": loc,
                    "scale": scale_est,
                    "size": size,
                    "offset": offset,
                }
                print(f"  -> Matched '{name}' at {loc} (confidence={val:.3f}, scale={scale_est:.2f})")

    if not matched_anchors:
        print(
            "[Refresh] Could not find reference icons on screen. "
            "Make sure the OSRS Prayer tab is open and visible, then press F10 to rescan."
        )
        return False

    # If at least 2 protection prayers matched, compute origin exclusively from them (highest accuracy)
    prayer_keys = [k for k in ("prot_mage", "prot_range", "prot_melee") if k in matched_anchors]
    ref_anchors = (
        [matched_anchors[k] for k in prayer_keys]
        if len(prayer_keys) >= 2
        else list(matched_anchors.values())
    )

    new_scale = float(np.median([m["scale"] for m in ref_anchors]))
    if new_scale != ui_scale:
        ui_scale = new_scale
        _template_cache.clear()
    origin_x = float(np.median([m["loc"][0] - m["offset"][0] * ui_scale for m in ref_anchors]))
    origin_y = float(np.median([m["loc"][1] - m["offset"][1] * ui_scale for m in ref_anchors]))

    # Update all coordinate tuple entries in clicking_areas and searching_areas
    for key, base_val in BASELINE_CLICKING_AREAS.items():
        if isinstance(base_val, tuple):
            clicking_areas[key] = _derive_box(base_val, origin_x, origin_y, ui_scale, screen_w, screen_h)
        else:
            clicking_areas[key] = base_val

    for key, base_val in BASELINE_SEARCHING_AREAS.items():
        if isinstance(base_val, tuple):
            searching_areas[key] = _derive_box(base_val, origin_x, origin_y, ui_scale, screen_w, screen_h)

    os.makedirs(ANCHORS_DIR, exist_ok=True)
    opened_tab_temporarily = False
    missing_prayer_anchors = any(
        not os.path.exists(os.path.join(ANCHORS_DIR, f"{pk}.png")) for pk in PRAYER_TEMPLATES
    )

    # If Prayer tab is not currently open during F10 calibration (or if any prayer anchor is missing), open it briefly
    if len(prayer_keys) < 2 and (open_prayer_tab or missing_prayer_anchors):
        print("  -> Opening Prayer tab briefly to calibrate exact prayer icon positions...")
        fast_click_spot(clicking_areas["prayer_tag"])
        time.sleep(0.15)
        screenshot_pil = pyautogui.screenshot()
        screen_bgr = cv2.cvtColor(np.array(screenshot_pil), cv2.COLOR_RGB2BGR)
        screen_gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
        opened_tab_temporarily = True

    # Scan the Prayer panel for all prayers in PRAYER_TEMPLATES only when Prayer tab is open (or during F10)
    px1, py1, px2, py2 = searching_areas.get("prayer_panel", (1820, 1035, 2055, 1265))
    panel_gray = screen_gray[py1:py2, px1:px2]
    panel_bgr = screen_bgr[py1:py2, px1:px2]

    matched_prayers_count = 0
    if panel_gray.size > 0 and (len(prayer_keys) >= 1 or open_prayer_tab or missing_prayer_anchors):
        for prayer_key, master_path in PRAYER_TEMPLATES.items():
            if not os.path.exists(master_path):
                continue
            tmpl = cv2.imread(master_path, 0)
            if tmpl is None:
                continue
            pmatch = match_template_multiscale(
                panel_gray, tmpl, scales=[ui_scale, 1.0], threshold=0.76
            )
            if pmatch is not None:
                pval, ploc, _, (pw, ph) = pmatch
                abs_x1 = px1 + ploc[0]
                abs_y1 = py1 + ploc[1]
                abs_x2 = min(screen_w - 1, abs_x1 + pw)
                abs_y2 = min(screen_h - 1, abs_y1 + ph)

                # Store constant clickable bounding box for this prayer
                clicking_areas[prayer_key] = (abs_x1, abs_y1, abs_x2, abs_y2)
                matched_prayers_count += 1

                # Tighten runtime searching_areas[prayer_key] to just the icon size (+2px margin) for fastest matching
                pad = max(2, int(round(2 * ui_scale)))
                searching_areas[prayer_key] = (
                    max(0, abs_x1 - pad),
                    max(0, abs_y1 - pad),
                    min(screen_w - 1, abs_x2 + pad),
                    min(screen_h - 1, abs_y2 + pad),
                )

                # Save a clean, tightly-trimmed anchor crop if the prayer is not currently lit up
                icon_crop = panel_bgr[ploc[1]:ploc[1] + ph, ploc[0]:ploc[0] + pw]
                if icon_crop.size > 0 and pval >= 0.80 and np.mean(icon_crop) < 95:
                    cv2.imwrite(os.path.join(ANCHORS_DIR, f"{prayer_key}.png"), auto_trim_crop(icon_crop, margin=1))

                print(f"  -> Calibrated prayer '{prayer_key}' box={clicking_areas[prayer_key]} search={searching_areas[prayer_key]} (conf={pval:.3f})")

    # Calibrate spells in SPELL_TEMPLATES (e.g. ice_barrage) during F10 or if magic tab is open
    missing_spell_anchors = any(
        os.path.exists(master_path) and not os.path.exists(os.path.join(ANCHORS_DIR, f"{sk}.png"))
        for sk, master_path in SPELL_TEMPLATES.items()
    )
    if open_prayer_tab or missing_spell_anchors:
        print("  -> Opening Magic tab briefly to calibrate exact spell icon positions...")
        fast_click_spot(clicking_areas["magic_tag"])
        time.sleep(0.12)
        screenshot_pil = pyautogui.screenshot()
        screen_bgr = cv2.cvtColor(np.array(screenshot_pil), cv2.COLOR_RGB2BGR)
        screen_gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
        opened_tab_temporarily = True

    mx1, my1, mx2, my2 = searching_areas.get("magic_panel", (1820, 920, 2110, 1290))
    mpanel_gray = screen_gray[my1:my2, mx1:mx2]
    mpanel_bgr = screen_bgr[my1:my2, mx1:mx2]
    if mpanel_gray.size > 0 and (open_prayer_tab or missing_spell_anchors):
        for spell_key, master_path in SPELL_TEMPLATES.items():
            if not os.path.exists(master_path):
                continue
            stmpl = cv2.imread(master_path, 0)
            if stmpl is None:
                continue
            smatch = match_template_multiscale(
                mpanel_gray, stmpl, scales=[ui_scale, 1.0], threshold=0.76
            )
            if smatch is not None:
                sval, sloc, _, (sw_icon, sh_icon) = smatch
                abs_x1 = mx1 + sloc[0]
                abs_y1 = my1 + sloc[1]
                abs_x2 = min(screen_w - 1, abs_x1 + sw_icon)
                abs_y2 = min(screen_h - 1, abs_y1 + sh_icon)

                clicking_areas[spell_key] = (abs_x1, abs_y1, abs_x2, abs_y2)
                ox, oy = BASELINE_ORIGIN
                BASELINE_CLICKING_AREAS[spell_key] = (
                    int(round(ox + (abs_x1 - origin_x) / ui_scale)),
                    int(round(oy + (abs_y1 - origin_y) / ui_scale)),
                    int(round(ox + (abs_x2 - origin_x) / ui_scale)),
                    int(round(oy + (abs_y2 - origin_y) / ui_scale)),
                )
                pad = max(2, int(round(2 * ui_scale)))
                searching_areas[spell_key] = (
                    max(0, abs_x1 - pad),
                    max(0, abs_y1 - pad),
                    min(screen_w - 1, abs_x2 + pad),
                    min(screen_h - 1, abs_y2 + pad),
                )
                spell_crop = mpanel_bgr[sloc[1]:sloc[1] + sh_icon, sloc[0]:sloc[0] + sw_icon]
                if spell_crop.size > 0 and sval >= 0.80:
                    cv2.imwrite(os.path.join(ANCHORS_DIR, f"{spell_key}.png"), auto_trim_crop(spell_crop, margin=1))
                print(f"  -> Calibrated spell '{spell_key}' box={clicking_areas[spell_key]} (conf={sval:.3f})")

    # Always lock 'blood_barrage' directly 1 column (-72px center-to-center) left of 'ice_barrage'
    if isinstance(clicking_areas.get("ice_barrage"), tuple) and len(clicking_areas["ice_barrage"]) == 4:
        ix1, iy1, ix2, iy2 = clicking_areas["ice_barrage"]
        icx = ix1 + 17.5 * ui_scale if (iy2 - iy1) >= int(round(34 * ui_scale)) else (ix1 + ix2) / 2.0
        icy = iy1 + 21.5 * ui_scale if (iy2 - iy1) >= int(round(34 * ui_scale)) else (iy1 + iy2) / 2.0
        bcx = icx - 72.0 * ui_scale
        bcy = icy
        r_half = max(6, int(round(10 * ui_scale)))
        bb_x1 = max(0, int(round(bcx - r_half)))
        bb_y1 = max(0, int(round(bcy - r_half)))
        bb_x2 = min(screen_w - 1, int(round(bcx + r_half)))
        bb_y2 = min(screen_h - 1, int(round(bcy + r_half)))
        clicking_areas["blood_barrage"] = (bb_x1, bb_y1, bb_x2, bb_y2)
        if isinstance(BASELINE_CLICKING_AREAS.get("ice_barrage"), tuple):
            bix1, biy1, _, biy2 = BASELINE_CLICKING_AREAS["ice_barrage"]
            BASELINE_CLICKING_AREAS["blood_barrage"] = (bix1 - 69, biy1 + 7, bix1 - 40, biy1 + 36)
        pad = max(2, int(round(2 * ui_scale)))
        searching_areas["blood_barrage"] = (
            max(0, bb_x1 - pad),
            max(0, bb_y1 - pad),
            min(screen_w - 1, bb_x2 + pad),
            min(screen_h - 1, bb_y2 + pad),
        )
        print(f"  -> Locked 'blood_barrage' directly left of 'ice_barrage': box={clicking_areas['blood_barrage']}")

    # Calibrate minimap Special Attack orb position (handles any window height since it's attached to minimap)
    _calibrate_spec_orb_from_screen(screen_gray, origin_x, origin_y, screen_w, screen_h)

    # Check if optional orb template exists for quick_prayers
    qp_path = os.path.join(ANCHORS_DIR, "quick_prayers.png")
    if os.path.exists(qp_path):
        qp_tmpl = cv2.imread(qp_path, 0)
        if qp_tmpl is not None:
            qp_match = match_template_multiscale(
                screen_gray, qp_tmpl, scales=[ui_scale, 1.0], threshold=0.80
            )
            if qp_match is not None:
                _, oloc, _, (ow, oh) = qp_match
                clicking_areas["quick_prayers"] = (oloc[0], oloc[1], oloc[0] + ow, oloc[1] + oh)

    if opened_tab_temporarily:
        fast_click_spot(clicking_areas["inventory_tag"])

    _template_cache.clear()
    save_areas_config()
    print(f"[Refresh] Areas updated successfully (origin=({int(origin_x)}, {int(origin_y)}), scale={ui_scale:.3f}).")
    return True


def on_f10_press(e):
    if e.event_type == keyboard.KEY_DOWN:
        refresh_areas(open_prayer_tab=True)


def weighted_random_point_in_area(area, center_weight=0.85):
    x_min, y_min, x_max, y_max = area
    center_x, center_y = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    width, height = x_max - x_min, y_max - y_min

    # Restrict clicks to the inner 50% around the exact center so clicks never drift near icon edges
    inner_rx = max(1.0, width * 0.25)
    inner_ry = max(1.0, height * 0.25)
    inner_x_min = int(round(center_x - inner_rx))
    inner_x_max = int(round(center_x + inner_rx))
    inner_y_min = int(round(center_y - inner_ry))
    inner_y_max = int(round(center_y + inner_ry))

    while True:
        # Generate a point using a tight normal distribution centered on the icon
        x = int(round(random.gauss(center_x, max(1.0, width * (1 - center_weight) / 2))))
        y = int(round(random.gauss(center_y, max(1.0, height * (1 - center_weight) / 2))))

        # Ensure the point lands strictly within the inner center region
        if inner_x_min <= x <= inner_x_max and inner_y_min <= y <= inner_y_max:
            return (x, y)

# def weighted_random_point_in_area(area, center_weight=0.7):
#     x_min, y_min, x_max, y_max = area
#     center_x, center_y = (x_min + x_max) / 2, (y_min + y_max) / 2
#     width, height = x_max - x_min, y_max - y_min

#     # Generate a point using a uniform distribution, then apply weighting
#     x = random.uniform(x_min, x_max)
#     y = random.uniform(y_min, y_max)

#     # Apply weighting towards the center
#     x = int(x * (1 - center_weight) + center_x * center_weight)
#     y = int(y * (1 - center_weight) + center_y * center_weight)

#     return (x, y)
def double_click_spot(area):
    spot = weighted_random_point_in_area(area)
    pyautogui.moveTo(spot[0], spot[1])
    pyautogui.click(spot[0], spot[1])
    time.sleep(random.uniform(0.05, 0.1))
    pyautogui.click(spot[0], spot[1])

def click_spot(area):
    spot = weighted_random_point_in_area(area)
    pyautogui.moveTo(spot[0], spot[1])
    pyautogui.click(spot[0], spot[1])
    # time.sleep(random.uniform(0.1, 0.5))

def click_spots(areas):
    for area in areas:
        spot = weighted_random_point_in_area(area)
        pyautogui.click(spot[0], spot[1])
        time.sleep(random.uniform(0.1, 0.5))


def get_inventory_slot_boxes(zigzag=True, detect_hw_base=22, detect_hh_base=20):
    """
    Compute all 28 OSRS inventory slot bounding boxes (7 rows x 4 columns)
    anchored from clicking_areas['last_inventory_spot'] (which is row=6, col=3).
    If zigzag=True, odd rows scan right-to-left for shorter mouse travel;
    if zigzag=False, all rows scan strictly top->bottom, left->right.
    Returns a list of (row, col, detect_box, click_box).
    """
    lx1, ly1, lx2, ly2 = clicking_areas["last_inventory_spot"]
    col3_cx = (lx1 + lx2) / 2.0
    row6_cy = (ly1 + ly2) / 2.0

    # At 1.0x baseline scale (360px wide side panel), slot pitch is 63px horizontal x 54px vertical
    step_x = 63.0 * ui_scale
    step_y = 54.0 * ui_scale
    detect_hw = max(12, int(round(detect_hw_base * ui_scale)))
    detect_hh = max(10, int(round(detect_hh_base * ui_scale)))
    click_hw = max(6, int(round(12 * ui_scale)))
    click_hh = max(6, int(round(11 * ui_scale)))

    slots = []
    for row in range(7):
        cols = (range(4) if (row % 2 == 0) else range(3, -1, -1)) if zigzag else range(4)
        for col in cols:
            cx = int(round(col3_cx - (3 - col) * step_x))
            cy = int(round(row6_cy - (6 - row) * step_y))
            detect_box = (
                max(0, cx - detect_hw),
                max(0, cy - detect_hh),
                cx + detect_hw,
                cy + detect_hh,
            )
            click_box = (
                max(0, cx - click_hw),
                max(0, cy - click_hh),
                cx + click_hw,
                cy + click_hh,
            )
            slots.append((row, col, detect_box, click_box))
    return slots


def is_slot_tagged_color(slot_bgr, style):
    """
    Detect if an inventory slot is tagged with RuneLite Inventory Tags for:
      - 'mage'  (Pure Blue #0000FF or Pure Cyan #00FFFF)
      - 'range' (Pure Green #00FF00)
      - 'melee'        (Pure Red #FF0000 — melee armor)
      - 'melee_weapon' (Pure Yellow #FFFF00 — melee mainhand weapons & offhand defenders; skipped on Numpad 0)
      - 'spec'         (Pure Magenta / Pink #FF00FF — special attack weapons)

    Why this never false-positives on untagged items (like Blighted Ice/Veng Sacks or potions):
    1. Every untagged OSRS item sprite is enclosed by a 1px pure-black silhouette border
       (RGB <= 15) where the item meets the brown inventory background (~BGR 38, 48, 55).
       RuneLite Inventory Tags replaces/tints that outer silhouette border with the tag color.
       So we check ONLY the outer silhouette border pixels adjacent to the inventory background,
       and reject any slot whose exterior silhouette border is still predominantly black.
    2. We require strict channel separation (suppressing Green for pure Blue so slate-blue
       Ice Sacks with G ~ 90-140 are ignored), and for Yellow ('melee_weapon') we exclude the
       top stack-quantity band so yellow stack digits (e.g. '5000' bolts) never match.
    """
    if slot_bgr is None or slot_bgr.size == 0:
        return False

    if style == "melee_weapon":
        # Exclude the top ~14px band where OSRS renders yellow (#FFFF00) stack counts (e.g. '5000' bolts)
        top_skip = min(slot_bgr.shape[0] // 2, max(11, int(round(14 * ui_scale))))
        slot_bgr = slot_bgr[top_skip:, :]
        if slot_bgr.size == 0:
            return False

    b = slot_bgr[:, :, 0].astype(np.int16)
    g = slot_bgr[:, :, 1].astype(np.int16)
    r = slot_bgr[:, :, 2].astype(np.int16)

    # 1. Locate the uniform brown OSRS inventory stone background (~BGR 38, 48, 55)
    bg_mask = (np.abs(b - 38) <= 14) & (np.abs(g - 48) <= 14) & (np.abs(r - 55) <= 14)
    # Dilate background by 2px so `exterior_border` captures the 1-2px outer silhouette of the item
    kernel = np.ones((5, 5), dtype=np.uint8)
    near_bg = cv2.dilate(bg_mask.astype(np.uint8), kernel, iterations=1) > 0
    exterior_border = near_bg & (~bg_mask)

    # Untagged items have a dark/black silhouette border (R<=38, G<=38, B<=38) where the item meets the background.
    # (Using <=38 instead of <=18 catches anti-aliased/xBR/bicubic-scaled black outlines such as on Teleport to House tablets,
    # whose outer outline blends with the brown stone to ~BGR 24..36 while its interior has a blue rune circle.)
    black_border_pixels = int(np.count_nonzero(exterior_border & (r <= 38) & (g <= 38) & (b <= 38)))

    if style == "mage":
        # Pure Blue (#0000FF): high B, BOTH R and G suppressed (excludes slate-blue Ice Sack where G ~ 90-140)
        pure_blue = (b >= 195) & (r <= 45) & (g <= 50) & ((b - g) >= 145) & ((b - r) >= 150)
        # Pure Cyan (#00FFFF): both B and G very high, R suppressed
        pure_cyan = (b >= 210) & (g >= 210) & (r <= 35) & (np.abs(b - g) <= 25)
        # Blended Blue Fill on the exterior border (when using Fill with Blue #0000FF)
        fill_border = (b >= 115) & (r <= 45) & (g <= 45) & ((b - g) >= 75) & ((b - r) >= 75)
        tag_mask = pure_blue | pure_cyan
    elif style == "range":
        # Pure Green (#00FF00): high G, both R and B suppressed
        tag_mask = (g >= 195) & (r <= 45) & (b <= 45) & ((g - r) >= 150) & ((g - b) >= 150)
        fill_border = (g >= 115) & (r <= 45) & (b <= 45) & ((g - r) >= 75) & ((g - b) >= 75)
    elif style == "melee":
        # Pure Red (#FF0000): high R, both G and B suppressed
        tag_mask = (r >= 195) & (g <= 45) & (b <= 45) & ((r - g) >= 150) & ((r - b) >= 150)
        fill_border = (r >= 115) & (g <= 45) & (b <= 45) & ((r - g) >= 75) & ((r - b) >= 75)
    elif style == "melee_weapon":
        # Pure Yellow (#FFFF00): both R and G high, B suppressed, R and G balanced
        tag_mask = (
            (r >= 195) & (g >= 195) & (b <= 45)
            & ((r - b) >= 150) & ((g - b) >= 150)
            & (np.abs(r - g) <= 45)
        )
        fill_border = (
            (r >= 115) & (g >= 115) & (b <= 45)
            & ((r - b) >= 75) & ((g - b) >= 75)
            & (np.abs(r - g) <= 40)
        )
    elif style == "spec":
        # Pure Magenta / Pink (#FF00FF): both R and B high, G suppressed, R and B balanced
        tag_mask = (
            (r >= 195) & (b >= 195) & (g <= 45)
            & ((r - g) >= 150) & ((b - g) >= 150)
            & (np.abs(r - b) <= 45)
        )
        fill_border = (
            (r >= 115) & (b >= 115) & (g <= 45)
            & ((r - g) >= 70) & ((b - g) >= 70)
            & (np.abs(r - b) <= 40)
        )
    else:
        return False

    # Count tag pixels lying directly on the item's exterior border touching the background
    border_tag_pixels = int(np.count_nonzero(exterior_border & (tag_mask | fill_border)))
    total_tag_pixels = int(np.count_nonzero(tag_mask))

    min_border_pixels = (
        max(6, int(round(9 * ui_scale)))
        if style == "melee_weapon"
        else max(8, int(round(12 * ui_scale)))
    )
    # A tagged item's outer silhouette has colored border pixels exceeding any stray dark border pixels
    if border_tag_pixels >= min_border_pixels and border_tag_pixels > black_border_pixels:
        return True
    # Fallback if item fills almost the entire slot: require strong pure neon tag count, at least some tag on the
    # exterior border (so interior-only blue icons like Teleport to House tablets with border_tag_pixels == 0 never match),
    # and no dark silhouette border
    min_total_pixels = (
        max(12, int(round(18 * (ui_scale ** 2))))
        if style == "melee_weapon"
        else max(16, int(round(24 * (ui_scale ** 2))))
    )
    if (
        total_tag_pixels >= min_total_pixels
        and border_tag_pixels >= max(4, min_border_pixels // 2)
        and black_border_pixels < min_border_pixels
    ):
        return True
    return False


@timing_decorator
def equip_tagged_gear(style, append_first_spec=False):
    """
    Take a SINGLE screenshot of the 28-slot inventory grid, find all slots tagged with
    the requested style(s) ('mage' = blue/cyan, 'range' = green, 'melee' = red armor,
    'melee_weapon' = yellow weapon/defender), and click them rapidly.
    If append_first_spec=True, also scans top->bottom, left->right for the 1st 'spec' (Magenta #FF00FF)
    tagged item, clicks it LAST, and records `_last_spec_equip_time` at that exact click.
    Also uses the captured inventory screenshot in the background to refresh the combo-eat slot cache.
    """
    global _last_spec_equip_time
    _last_spec_equip_time = None
    styles = (style,) if isinstance(style, str) else tuple(style)

    slots = get_inventory_slot_boxes(zigzag=True, detect_hw_base=27, detect_hh_base=25)
    inv_pad = max(14, int(round(18 * ui_scale)))
    ux1 = max(0, min(s[2][0] for s in slots) - inv_pad)
    uy1 = max(0, min(s[2][1] for s in slots) - inv_pad)
    ux2 = max(s[2][2] for s in slots) + inv_pad
    uy2 = max(s[2][3] for s in slots) + inv_pad

    shot = pyautogui.screenshot(region=(ux1, uy1, ux2 - ux1, uy2 - uy1))
    inv_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    # Refresh the combo-eat slot cache asynchronously using this inventory screenshot
    threading.Thread(
        target=update_combo_eat_cache_from_bgr,
        args=(inv_bgr.copy(), ux1, uy1, True),
        daemon=True,
    ).start()

    matched_slots = []
    for row, col, (dx1, dy1, dx2, dy2), click_box in get_inventory_slot_boxes(zigzag=True):
        slot_bgr = inv_bgr[dy1 - uy1:dy2 - uy1, dx1 - ux1:dx2 - ux1]
        if any(is_slot_tagged_color(slot_bgr, st) for st in styles):
            matched_slots.append((row, col, click_box, False))

    first_spec_slot = None
    if append_first_spec:
        # Scan strictly top->bottom (row 0..6), left->right (col 0..3) for the 1st Magenta ('spec') item
        for row, col, (dx1, dy1, dx2, dy2), click_box in get_inventory_slot_boxes(zigzag=False):
            slot_bgr = inv_bgr[dy1 - uy1:dy2 - uy1, dx1 - ux1:dx2 - ux1]
            if is_slot_tagged_color(slot_bgr, "spec"):
                first_spec_slot = (row, col, click_box, True)
                break
        if first_spec_slot is not None:
            matched_slots.append(first_spec_slot)

    for idx, (row, col, click_box, is_spec_item) in enumerate(matched_slots):
        if idx > 0:
            time.sleep(random.uniform(0.012, 0.022))
        fast_click_spot(click_box)
        if is_spec_item:
            _last_spec_equip_time = time.time()

    style_label = "+".join(styles)
    spec_info = f" + spec at {(first_spec_slot[0], first_spec_slot[1])}" if first_spec_slot else ""
    print(f"[Gear] Switched '{style_label}' gear{spec_info} ({len(matched_slots)} items clicked: {[(r, c) for r, c, _, _ in matched_slots]}).")
    return len(matched_slots)


def select_spell(spell_key="ice_barrage"):
    """Click the exact center of a calibrated spell slot ('ice_barrage' or 'blood_barrage') on the Magic tab."""
    if spell_key in ("ice_barrage", "blood_barrage") and isinstance(clicking_areas.get("ice_barrage"), tuple):
        ix1, iy1, ix2, iy2 = clicking_areas["ice_barrage"]
        # ice_barrage.png (34x37) has 3px left & 7px top background padding; true 29x29 icon center is (+17.5, +21.5)
        icx = ix1 + 17.5 * ui_scale if (iy2 - iy1) >= int(round(34 * ui_scale)) else (ix1 + ix2) / 2.0
        icy = iy1 + 21.5 * ui_scale if (iy2 - iy1) >= int(round(34 * ui_scale)) else (iy1 + iy2) / 2.0
        cx = icx - 72.0 * ui_scale if spell_key == "blood_barrage" else icx
        cy = icy
        r_half = max(3, int(round(5 * ui_scale)))
        box = (
            max(0, int(round(cx - r_half))),
            max(0, int(round(cy - r_half))),
            max(1, int(round(cx + r_half))),
            max(1, int(round(cy + r_half))),
        )
        if spell_key == "blood_barrage":
            clicking_areas["blood_barrage"] = box
    else:
        box = clicking_areas.get(spell_key)
    if isinstance(box, tuple) and len(box) == 4:
        fast_click_spot(box)
        print(f"[Magic] Selected spell '{spell_key}' at {box}.")
    elif spell_key in SPELL_TEMPLATES:
        find_and_click_image(SPELL_TEMPLATES[spell_key], searching_areas.get("magic_panel", searching_areas["inventory"]), fast=True)


def _inspect_spec_orb_state(allow_rescan=False):
    """
    Capture the minimap Special Attack orb patch and classify its visual state:
      - 'active'  : Spec is already queued/glowing (spec_orb_active.png)
      - 'cyan'    : Weapon has a Special Attack bar and spec is unactive (cyan orb fill, 25%..100% energy)
      - 'no_spec' : Equipped weapon has NO Special Attack bar (grey/non-cyan orb, spec_orb_nospecweapon.png)
    Returns (state, click_box, debug_scores).
    """
    unactive_tmpl = get_cached_template(SPEC_ORB_TEMPLATES["unactive"], color=True)
    active_tmpl = get_cached_template(SPEC_ORB_TEMPLATES["active"], color=True)
    nospec_tmpl = get_cached_template(SPEC_ORB_TEMPLATES["no_spec"], color=True)
    if unactive_tmpl is None:
        return "cyan", clicking_areas["spec"], {}

    th, tw = unactive_tmpl.shape[:2]
    max_tw = max([tw] + [t.shape[1] for t in (active_tmpl, nospec_tmpl) if t is not None])
    max_th = max([th] + [t.shape[0] for t in (active_tmpl, nospec_tmpl) if t is not None])
    pad = max(4, int(round(6 * ui_scale)))
    sbox = searching_areas.get("spec")
    if not (isinstance(sbox, tuple) and len(sbox) == 4):
        bx1, by1, bx2, by2 = clicking_areas["spec"]
        sbox = (max(0, bx1 - pad), max(0, by1 - pad), bx2 + pad, by2 + pad)

    sx1, sy1, sx2, sy2 = sbox
    sx2 = max(sx2, sx1 + max_tw + 4)
    sy2 = max(sy2, sy1 + max_th + 4)

    shot = pyautogui.screenshot(region=(sx1, sy1, sx2 - sx1, sy2 - sy1))
    patch_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    def _score_patch(p_bgr, px1, py1):
        u_val, u_loc = -1.0, (0, 0)
        if p_bgr.shape[0] >= th and p_bgr.shape[1] >= tw:
            _, u_val, _, u_loc = cv2.minMaxLoc(cv2.matchTemplate(p_bgr, unactive_tmpl, cv2.TM_CCOEFF_NORMED))
        a_val, a_loc = -1.0, (0, 0)
        if active_tmpl is not None and p_bgr.shape[0] >= active_tmpl.shape[0] and p_bgr.shape[1] >= active_tmpl.shape[1]:
            _, a_val, _, a_loc = cv2.minMaxLoc(cv2.matchTemplate(p_bgr, active_tmpl, cv2.TM_CCOEFF_NORMED))
        n_val, n_loc = -1.0, (0, 0)
        if nospec_tmpl is not None and p_bgr.shape[0] >= nospec_tmpl.shape[0] and p_bgr.shape[1] >= nospec_tmpl.shape[1]:
            _, n_val, _, n_loc = cv2.minMaxLoc(cv2.matchTemplate(p_bgr, nospec_tmpl, cv2.TM_CCOEFF_NORMED))

        b = p_bgr[:, :, 0].astype(np.int16)
        g = p_bgr[:, :, 1].astype(np.int16)
        r = p_bgr[:, :, 2].astype(np.int16)
        # 1. Vivid deep-cyan orb fill (ONLY present when spec orb is UNACTIVE and weapon has a spec bar: R <= 42, B-R >= 80)
        #    When the spec orb is ACTIVE, the orb background desaturates to a lighter teal-glow (R >= 49, B-R in 25..75),
        #    so strong_cyan_px drops to 0 while active_glow_px spikes!
        strong_cyan_px = int(np.count_nonzero((b >= 115) & (g >= 95) & (r <= 42) & ((b - r) >= 80) & ((g - r) >= 60)))
        # 2. Active cyan-teal glow pixels (present ONLY when spec orb is ACTIVE: R in 48..140, G >= 95, B >= 105, B-R in 25..80)
        active_glow_px = int(
            np.count_nonzero(
                (r >= 48) & (r <= 140)
                & (g >= 95) & (b >= 105)
                & ((b - r) >= 25) & ((b - r) <= 80)
                & ((g - r) >= 20)
            )
        )
        # 3. Any cyan/teal tint (present in both unactive cyan orb and active cyan-glow ring, absent in grey no_spec orb)
        any_cyan_px = int(np.count_nonzero((b - r) >= 25))
        return u_val, u_loc, a_val, a_loc, n_val, n_loc, strong_cyan_px, active_glow_px, any_cyan_px

    u_val, u_loc, a_val, a_loc, n_val, n_loc, strong_cyan_px, active_glow_px, any_cyan_px = _score_patch(patch_bgr, sx1, sy1)

    # One-time fallback calibration only if spec orb was never calibrated yet and no template matched
    if allow_rescan and not _spec_orb_calibrated and max(u_val, a_val, n_val) < 0.72:
        full_shot = pyautogui.screenshot()
        full_bgr = cv2.cvtColor(np.array(full_shot), cv2.COLOR_RGB2BGR)
        full_gray = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2GRAY)
        sh, sw = full_gray.shape[:2]
        pm_box = clicking_areas.get("prot_mage", BASELINE_CLICKING_AREAS["prot_mage"])
        if _calibrate_spec_orb_from_screen(full_gray, pm_box[0], pm_box[1], sw, sh):
            sx1, sy1, sx2, sy2 = searching_areas["spec"]
            sx2 = max(sx2, sx1 + max_tw + 4)
            sy2 = max(sy2, sy1 + max_th + 4)
            patch_bgr = full_bgr[sy1:sy2, sx1:sx2]
            u_val, u_loc, a_val, a_loc, n_val, n_loc, strong_cyan_px, active_glow_px, any_cyan_px = _score_patch(patch_bgr, sx1, sy1)

    inset_x = max(2, int(round(4 * ui_scale)))
    inset_y = max(2, int(round(4 * ui_scale)))

    def _box_from_loc(loc, bw, bh):
        return (
            sx1 + loc[0] + inset_x,
            sy1 + loc[1] + inset_y,
            max(sx1 + loc[0] + inset_x + 2, sx1 + loc[0] + bw - inset_x),
            max(sy1 + loc[1] + inset_y + 2, sy1 + loc[1] + bh - inset_y),
        )

    min_cyan = max(12, int(round(18 * (ui_scale ** 2))))
    min_active_glow = max(20, int(round(35 * (ui_scale ** 2))))
    scores = {
        "unactive": u_val,
        "active": a_val,
        "no_spec": n_val,
        "strong_cyan_px": strong_cyan_px,
        "active_glow_px": active_glow_px,
        "any_cyan_px": any_cyan_px,
    }

    # 1. Active glowing spec orb (spec already queued — NEVER click again!)
    #    Checked FIRST: an active spec orb has strong_cyan_px < min_cyan (its deep cyan fill turns into
    #    a bright desaturated teal glow where R >= 48) OR matches spec_orb_active.png better than unactive.
    if (
        (a_val >= u_val and a_val >= 0.70 and any_cyan_px >= min_cyan)
        or (active_glow_px >= min_active_glow and active_glow_px > strong_cyan_px * 2)
        or (any_cyan_px >= min_cyan and strong_cyan_px < min_cyan)
    ):
        if a_val >= 0.70 and active_tmpl is not None:
            ah, aw = active_tmpl.shape[:2]
            clicking_areas["spec"] = _box_from_loc(a_loc, aw, ah)
        return "active", clicking_areas["spec"], scores

    # 2. Non-cyan / grey orb (equipped weapon has NO Special Attack bar: both any_cyan_px and strong_cyan_px are ~0)
    if any_cyan_px < min_cyan and strong_cyan_px < min_cyan:
        if n_val >= 0.72 and nospec_tmpl is not None:
            nh, nw = nospec_tmpl.shape[:2]
            clicking_areas["spec"] = _box_from_loc(n_loc, nw, nh)
        return "no_spec", clicking_areas["spec"], scores

    # 3. Cyan unactive spec orb (25%..100% energy, has deep strong_cyan_px >= min_cyan, ready to click immediately)
    if strong_cyan_px >= min_cyan:
        if u_val >= 0.72:
            clicking_areas["spec"] = _box_from_loc(u_loc, tw, th)
        return "cyan", clicking_areas["spec"], scores

    return "no_spec", clicking_areas["spec"], scores


@timing_decorator
def activate_spec_orb(spec_equip_time=None, restore_pos=None):
    """
    Check the Special Attack orb next to the minimap and click it ONLY if it is not yet activated:
      - If the orb is already 'active' (glowing): skip clicking and restore cursor immediately.
      - If the orb is 'cyan' (previous weapon already had a Special Attack bar, or tick already arrived):
        click the Spec Orb immediately with ZERO delay and restore cursor.
      - If the orb is 'no_spec' (another color other than cyan — previous weapon had NO Special Attack bar):
        restore cursor immediately so the user can aim freely, wait until the orb turns cyan (or ~0.6s
        has elapsed since `spec_equip_time`), then click the Spec Orb last and restore the live cursor.
    """
    global _combo_dwell_pause_until
    state, cbox, scores = _inspect_spec_orb_state(allow_rescan=True)

    if state == "active":
        if restore_pos is not None:
            pyautogui.moveTo(restore_pos[0], restore_pos[1], _pause=False)
        print(
            f"[Spec] Spec orb already active (active={scores.get('active', -1):.3f}, "
            f"unactive={scores.get('unactive', -1):.3f}) — skipping."
        )
        return False

    if state == "cyan":
        fast_click_spot(cbox)
        if restore_pos is not None:
            pyautogui.moveTo(restore_pos[0], restore_pos[1], _pause=False)
        print(
            f"[Spec] Activated cyan spec orb immediately (unactive={scores.get('unactive', -1):.3f}, "
            f"cyan_px={scores.get('strong_cyan_px', 0)})."
        )
        return True

    # Orb is NOT cyan (previous weapon had no Special Attack bar):
    # Restore cursor right away so user can aim at opponent while waiting for the 0.6s game tick
    if restore_pos is not None:
        pyautogui.moveTo(restore_pos[0], restore_pos[1], _pause=False)

    if spec_equip_time is None:
        # Called standalone (e.g. F9 Gmaul combo or spec weapon was already held)
        fast_click_spot(cbox)
        if restore_pos is not None:
            cur_x, cur_y = pyautogui.position()
            pyautogui.moveTo(cur_x, cur_y, _pause=False)
        return True

    # Poll every 20ms until the orb turns cyan on the next server tick (or 0.6s + ping grace has passed)
    min_deadline = spec_equip_time + 0.60
    max_deadline = spec_equip_time + 0.75
    _combo_dwell_pause_until = max(_combo_dwell_pause_until, max_deadline + 0.15)

    while True:
        now = time.time()
        if now >= max_deadline:
            break
        time.sleep(0.020)
        state, cbox, scores = _inspect_spec_orb_state(allow_rescan=False)
        if state in ("cyan", "active"):
            break
        if time.time() >= min_deadline and scores.get("no_spec", -1.0) < 0.72:
            # Past 0.6s and no longer matching the grey no-spec orb (e.g. low spec energy)
            break

    if state == "active":
        print("[Spec] Spec orb became active during tick wait — skipping click.")
        return False

    cur_x, cur_y = pyautogui.position()
    fast_click_spot(cbox)
    pyautogui.moveTo(cur_x, cur_y, _pause=False)
    waited = time.time() - spec_equip_time
    print(
        f"[Spec] Previous weapon had no spec bar — clicked spec orb last after {waited:.3f}s "
        f"(state={state}, unactive={scores.get('unactive', -1):.3f}, no_spec={scores.get('no_spec', -1):.3f})."
    )
    return True


@timing_decorator
def execute_mage_switch():
    """Swap to Mage gear (Blue/Cyan tag), activate Augury, select active barrage spell (Ice/Blood), and restore cursor."""
    global _combo_dwell_pause_until, current_equipped_style
    _combo_dwell_pause_until = time.time() + 0.35
    current_equipped_style = "mage"
    orig_x, orig_y = pyautogui.position()

    # 1. Open Inventory and equip Mage gear
    fast_click_spot(clicking_areas["inventory_tag"])
    time.sleep(random.uniform(0.055, 0.07))
    equip_tagged_gear("mage")

    # 2. Open Prayer tab and activate Augury (if not already active)
    fast_click_spot(clicking_areas["prayer_tag"])
    time.sleep(random.uniform(0.065, 0.08))
    activate_prayers("augury")

    # 3. Open Magic tab and select active Barrage spell ('ice_barrage' or 'blood_barrage')
    fast_click_spot(clicking_areas["magic_tag"])
    time.sleep(random.uniform(0.055, 0.07))
    select_spell(active_barrage_spell)

    # 4. Return cursor to its original position so user can immediately click target
    pyautogui.moveTo(orig_x, orig_y, _pause=False)


def on_numpad1_press(e):
    """Numpad 1: Swap to Mage gear, activate Augury, select active barrage spell, and restore cursor."""
    if e.event_type == keyboard.KEY_DOWN:
        execute_mage_switch()


def toggle_barrage_spell(e):
    """Toggle the spell selected by Numpad 1 between 'ice_barrage' and 'blood_barrage' on F12 press."""
    global active_barrage_spell
    if e.event_type == keyboard.KEY_DOWN:
        active_barrage_spell = (
            "blood_barrage" if active_barrage_spell == "ice_barrage" else "ice_barrage"
        )
        print(f"[Magic] Numpad 1 barrage spell toggled to '{active_barrage_spell}'.")


@timing_decorator
def execute_range_switch():
    """Swap to Range gear (Green tag), activate Rigour, return to Inventory tab, and restore cursor."""
    global _combo_dwell_pause_until, current_equipped_style
    _combo_dwell_pause_until = time.time() + 0.35
    current_equipped_style = "range"
    orig_x, orig_y = pyautogui.position()

    # 1. Open Inventory and equip Range gear
    fast_click_spot(clicking_areas["inventory_tag"])
    time.sleep(random.uniform(0.055, 0.07))
    equip_tagged_gear("range")

    # 2. Open Prayer tab and activate Rigour (if not already active)
    fast_click_spot(clicking_areas["prayer_tag"])
    time.sleep(random.uniform(0.065, 0.08))
    activate_prayers("rigour")

    # 3. Return to Inventory tab and restore cursor to original position
    fast_click_spot(clicking_areas["inventory_tag"])
    pyautogui.moveTo(orig_x, orig_y, _pause=False)


def on_numpad2_press(e):
    """Numpad 2: Swap to Range gear, activate Rigour, return to Inventory tab, and restore cursor."""
    if e.event_type == keyboard.KEY_DOWN:
        execute_range_switch()


@timing_decorator
def execute_melee_switch():
    """Swap to Melee armor (Red tag) + Melee weapon/defender (Yellow tag), activate Piety, return to Inventory tab, and restore cursor."""
    global _combo_dwell_pause_until, current_equipped_style
    _combo_dwell_pause_until = time.time() + 0.35
    current_equipped_style = "melee"
    orig_x, orig_y = pyautogui.position()

    # 1. Open Inventory and equip both Red ('melee') armor and Yellow ('melee_weapon') weapon/defender
    fast_click_spot(clicking_areas["inventory_tag"])
    time.sleep(random.uniform(0.055, 0.07))
    equip_tagged_gear(("melee", "melee_weapon"))

    # 2. Open Prayer tab and activate Piety (if not already active)
    fast_click_spot(clicking_areas["prayer_tag"])
    time.sleep(random.uniform(0.065, 0.08))
    activate_prayers("piety")

    # 3. Return to Inventory tab and restore cursor to original position
    fast_click_spot(clicking_areas["inventory_tag"])
    pyautogui.moveTo(orig_x, orig_y, _pause=False)


def on_numpad3_press(e):
    """Numpad 3: Swap to Melee gear (Red armor + Yellow weapon/defender), activate Piety, return to Inventory tab, and restore cursor."""
    if e.event_type == keyboard.KEY_DOWN:
        execute_melee_switch()


@timing_decorator
# @throttle
def on_numpad0_press(e):
    """
    Numpad 0: Swap to Melee armor (Red #FF0000 tag, skipping Yellow #FFFF00 melee weapons) + 1st Spec weapon
    (Magenta #FF00FF tag) last, activate Piety, return to Inventory tab, and click Spec Orb last:
      - Immediately with zero delay if Spec Orb is already cyan (previous weapon had a Special Attack bar).
      - After ~0.6s / once Spec Orb turns cyan if previous weapon had NO Special Attack bar.
    """
    global _combo_dwell_pause_until, current_equipped_style
    if e.event_type == keyboard.KEY_DOWN:
        _combo_dwell_pause_until = time.time() + 0.35
        current_equipped_style = "melee"
        orig_x, orig_y = pyautogui.position()

        # 1. Open Inventory, equip ONLY Red melee armor (skipping Yellow melee weapons), then click 1st Magenta spec weapon last
        fast_click_spot(clicking_areas["inventory_tag"])
        time.sleep(random.uniform(0.055, 0.07))
        equip_tagged_gear("melee", append_first_spec=True)
        spec_equip_time = _last_spec_equip_time

        # 2. Open Prayer tab and activate Piety (if not already active)
        fast_click_spot(clicking_areas["prayer_tag"])
        time.sleep(random.uniform(0.065, 0.08))
        activate_prayers("piety")

        # 3. Return to Inventory tab, then click Spec Orb immediately (if cyan) or after 0.6s tick (if non-cyan)
        fast_click_spot(clicking_areas["inventory_tag"])
        activate_spec_orb(spec_equip_time=spec_equip_time, restore_pos=(orig_x, orig_y))


def is_prayer_active_glow(patch_bgr):
    """
    Check if an OSRS prayer slot already has the bright beige/yellow active glow behind the icon.
    Inactive prayer background is dark stone (~BGR 38, 48, 55); active glow is bright (~BGR 100, 185, 205).
    """
    b = patch_bgr[:, :, 0].astype(np.int16)
    g = patch_bgr[:, :, 1].astype(np.int16)
    r = patch_bgr[:, :, 2].astype(np.int16)
    glow_mask = (r >= 145) & (g >= 125) & ((r - b) >= 35)
    return float(np.mean(glow_mask)) >= 0.15


@timing_decorator
def activate_prayers(*prayer_keys):
    """
    Check and activate one or more prayers using a SINGLE screenshot for all of them.
    Skips any prayer that is already active (max_val <= 0.80) so it never toggles an active prayer OFF.
    """
    tasks = []
    pad = max(2, int(round(2 * ui_scale)))
    for pk in prayer_keys:
        anchor_crop_path = os.path.join(ANCHORS_DIR, f"{pk}.png")
        tmpl_path = anchor_crop_path if os.path.exists(anchor_crop_path) else PRAYER_TEMPLATES.get(pk)
        tmpl = get_cached_template(tmpl_path) if tmpl_path else None
        if tmpl is None:
            continue
        th, tw = tmpl.shape[:2]
        box = clicking_areas.get(pk)
        if isinstance(box, tuple) and len(box) == 4:
            x1, y1, x2, y2 = box
            sbox = searching_areas.get(pk, (max(0, x1 - pad), max(0, y1 - pad), x2 + pad, y2 + pad))
        else:
            sbox = searching_areas.get("prayer_panel", searching_areas["prayers"])
        sx1, sy1, sx2, sy2 = sbox
        sx2 = max(sx2, sx1 + tw + 2)
        sy2 = max(sy2, sy1 + th + 2)
        tasks.append((pk, tmpl, (sx1, sy1, sx2, sy2)))

    if not tasks:
        return

    # Grab ONE screenshot covering the bounding box of all requested prayers
    ux1 = min(t[2][0] for t in tasks)
    uy1 = min(t[2][1] for t in tasks)
    ux2 = max(t[2][2] for t in tasks)
    uy2 = max(t[2][3] for t in tasks)

    shot = pyautogui.screenshot(region=(ux1, uy1, ux2 - ux1, uy2 - uy1))
    union_gray = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2GRAY)

    clicked_any = False
    for pk, tmpl, (sx1, sy1, sx2, sy2) in tasks:
        sub_gray = union_gray[sy1 - uy1:sy2 - uy1, sx1 - ux1:sx2 - ux1]
        th, tw = tmpl.shape[:2]
        if sub_gray.shape[0] < th or sub_gray.shape[1] < tw:
            continue
        res = cv2.matchTemplate(sub_gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > 0.8:
            matched_box = (
                sx1 + max_loc[0],
                sy1 + max_loc[1],
                sx1 + max_loc[0] + tw,
                sy1 + max_loc[1] + th,
            )
            clicking_areas[pk] = matched_box
            if clicked_any:
                time.sleep(random.uniform(0.015, 0.025))
            fast_click_spot(matched_box)
            clicked_any = True
            print(f"[Prayer] Activated '{pk}' (max_val={max_val:.3f})")
        else:
            print(f"[Prayer] '{pk}' already active or not matched (max_val={max_val:.3f}) — skipping.")


def activate_prayer(prayer_key):
    activate_prayers(prayer_key)


@timing_decorator
# @throttle
def on_numpad4_press(e):
    """Numpad 4: Activate Protect from Magic + Augury, then return to Inventory tab."""
    global _combo_dwell_pause_until
    if e.event_type == keyboard.KEY_DOWN:
        _combo_dwell_pause_until = time.time() + 0.3
        fast_click_spot(clicking_areas["prayer_tag"])
        time.sleep(random.uniform(0.065, 0.08))
        activate_prayers("prot_mage", "augury")
        fast_click_spot(clicking_areas["inventory_tag"])


@timing_decorator
# @throttle
def on_numpad5_press(e):
    """Numpad 5: Activate Protect from Missiles, then return to Inventory tab."""
    global _combo_dwell_pause_until
    if e.event_type == keyboard.KEY_DOWN:
        _combo_dwell_pause_until = time.time() + 0.3
        fast_click_spot(clicking_areas["prayer_tag"])
        time.sleep(random.uniform(0.065, 0.08))
        activate_prayers("prot_range")
        fast_click_spot(clicking_areas["inventory_tag"])


@timing_decorator
# @throttle
def on_numpad6_press(e):
    """Numpad 6: Activate Protect from Melee, then return to Inventory tab."""
    global _combo_dwell_pause_until
    if e.event_type == keyboard.KEY_DOWN:
        _combo_dwell_pause_until = time.time() + 0.3
        fast_click_spot(clicking_areas["prayer_tag"])
        time.sleep(random.uniform(0.065, 0.08))
        activate_prayers("prot_melee")
        fast_click_spot(clicking_areas["inventory_tag"])

# Pre-cached combo-eat queues updated in the background during inventory dwell time:
# Each entry is [row, col, click_box, item_name, remaining_doses]
_combo_cache_lock = Lock()
_combo_eat_cache = {
    "hard_food": [],
    "brew": [],
    "karambwan": [],
}
_combo_cache_initialized = False
_combo_dwell_pause_until = 0.0
_auto_eat_cooldown_until = 0.0
INVENTORY_DWELL_POLL_INTERVAL = 0.15  # Background scan interval (150ms) for HP bar + inventory dwell cache
AUTO_EAT_HP_THRESHOLD = 50.0          # Automatically combo-eat whenever HP falls below 50
AUTO_EAT_COOLDOWN = 1.25              # Seconds (~2 ticks) to wait after auto-eating before re-triggering

# Pre-cached Granite Maul inventory click box and F9 next-left-click arming state
_cached_gmaul_box = None
gmaul_armed = False
_gmaul_core_tmpl = None
_last_read_hp = None
_current_wild_level = None
_last_wild_scan_time = 0.0
WILD_SCAN_INTERVAL = 0.60  # Scan Wilderness level every ~0.6s (1 game tick) in background

# OSRS Bold 12pt (b12_full) 15px-tall digit bitmaps (0..9) for reading 'Level: XX' below the minimap skull
_WILD_DIGIT_BITMAPS = {
    0: [
        "..#####..",
        ".#######.",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        ".#######.",
        "..#####..",
    ],
    1: [
        "...#...",
        "..###..",
        ".####..",
        "##.##..",
        "#..##..",
        "...##..",
        "...##..",
        "...##..",
        "...##..",
        "...##..",
        "...##..",
        "...##..",
        "...##..",
        "..###..",
        "#######",
    ],
    2: [
        "..####....",
        "..#####...",
        ".#.....#..",
        "........#.",
        "........##",
        "........#.",
        ".......#..",
        "......##..",
        ".....#....",
        "....#.....",
        "...##.....",
        "..#.......",
        ".#........",
        "###.......",
        ".########.",
    ],
    3: [
        ".######..",
        "########.",
        "#......##",
        ".......##",
        ".......##",
        "......##.",
        "..#####..",
        "..#####..",
        "......##.",
        ".......##",
        ".......##",
        ".......##",
        "#......##",
        "########.",
        ".######..",
    ],
    4: [
        "#........",
        "##.......",
        "##.......",
        "##.......",
        "##.......",
        "##.......",
        "##...#...",
        "##..##...",
        "##..##...",
        "##..##...",
        "##..###..",
        "#########",
        "....##...",
        "....##...",
        ".....#...",
    ],
    5: [
        ".#######",
        "########",
        "##......",
        "##......",
        "###.....",
        ".####...",
        ".....#..",
        ".....##.",
        "......##",
        "......##",
        "......##",
        "......##",
        ".#....##",
        ".#....##",
        "..####..",
    ],
    6: [
        "...###...",
        "...###...",
        ".##...#..",
        "##.......",
        "##.......",
        "##.......",
        "##.###...",
        "##.###...",
        "###...##.",
        "##.....##",
        "##.....##",
        "##.....##",
        ".##...##.",
        "..#...#..",
        "...###...",
    ],
    7: [
        "#########",
        "#########",
        ".......##",
        "......##.",
        "......##.",
        ".....##..",
        ".....##..",
        "....##...",
        "....##...",
        "...##....",
        "...##....",
        "..##.....",
        "..##.....",
        "..##.....",
        "..##.....",
    ],
    8: [
        "..#####..",
        ".#######.",
        "##.....##",
        "##.....##",
        "##.....##",
        ".##...##.",
        "..#####..",
        "..#####..",
        ".##...##.",
        "##.....##",
        "##.....##",
        "##.....##",
        "##.....##",
        ".#######.",
        "..#####..",
    ],
    9: [
        "..######..",
        ".########.",
        "##......##",
        "##......##",
        "##......##",
        "##......##",
        ".###....##",
        "..########",
        "...#######",
        "........##",
        "........##",
        "........##",
        "........##",
        "........##",
        "........##",
    ],
}

# 15x47 binary bitmap of the yellow 'Level:' prefix rendered right below the Wilderness skull
_WILD_LEVEL_PREFIX_BITMAP = [
    "....#.......................................#..",
    "...##.......................................##.",
    "...##.......................................##.",
    "...##.......................................##.",
    "...##.......................................##.",
    "...##.......................................##.",
    "...##.........####.....#.....#.....####.....##.",
    "...##.........#####....##....##....#####....##.",
    "...##.......##....##...##....#...##....##...##.",
    "...##.......##....##....##..#....##....##...##.",
    "...##.......###...##....##.##....###...##...##.",
    "...##.......######.......#.##....######.....##.",
    "...##.......##............##.....##.........##.",
    "...###.......#............##......#.........##.",
    "....#######...######......#........######...#..",
]

_WILD_DIGIT_TMPLS = {
    d: cv2.resize(
        np.array([[1.0 if ch == "#" else 0.0 for ch in r] for r in rows], dtype=np.float32),
        (10, 15),
        interpolation=cv2.INTER_NEAREST,
    )
    for d, rows in _WILD_DIGIT_BITMAPS.items()
}
_WILD_PREFIX_RAW = np.array(
    [[1 if ch == "#" else 0 for ch in r] for r in _WILD_LEVEL_PREFIX_BITMAP], dtype=np.uint8
)
_WILD_PREFIX_DIL = cv2.dilate(_WILD_PREFIX_RAW, np.ones((2, 2), dtype=np.uint8)).astype(np.float32)


def _get_wild_level_search_box():
    """
    Return the (x1, y1, x2, y2) region below the minimap where the Wilderness skull and 'Level: XX'
    are located at a fixed offset relative to the Special Attack orb (and horizontally aligned with prayer_tag).
    In wild_teleport_analysis.png & wild_teleport_analysis2.png:
      - spec_orb is at (1564, 213) / (1575, 216)
      - 'Level: 51' / 'Level: 56' is at (1658, 295, 1735, 310) / (1668, 298, 1745, 313)
      -> Offset from spec_orb top-left is (+94, +82) to (+175, +98).
    """
    sbox = searching_areas.get("spec") or clicking_areas.get("spec")
    pbox = clicking_areas.get("prayer_tag")
    if isinstance(sbox, tuple) and len(sbox) == 4:
        sx, sy = sbox[0], sbox[1]
        x1 = max(0, int(round(sx + 65 * ui_scale)))
        y1 = max(0, int(round(sy + 55 * ui_scale)))
        x2 = int(round(sx + 215 * ui_scale))
        y2 = int(round(sy + 135 * ui_scale))
        if isinstance(pbox, tuple) and len(pbox) == 4:
            px = pbox[0]
            x1 = min(x1, max(0, int(round(px - 60 * ui_scale))))
            x2 = max(x2, int(round(px + 65 * ui_scale)))
        return (x1, y1, x2, y2)
    if isinstance(pbox, tuple) and len(pbox) == 4:
        px = pbox[0]
        return (
            max(0, int(round(px - 60 * ui_scale))),
            int(round(255 * ui_scale)),
            int(round(px + 65 * ui_scale)),
            int(round(350 * ui_scale)),
        )
    return (1620, 260, 1775, 345)


def read_wilderness_level_from_bgr(patch_bgr):
    """
    Detect and read the numeric Wilderness level ('Level: 1' .. 'Level: 56') from the BGR patch below the minimap.
    Returns int (1..60) when inside the Wilderness, or None when not in the Wilderness.
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return None

    b = patch_bgr[:, :, 0].astype(np.int16)
    g = patch_bgr[:, :, 1].astype(np.int16)
    r = patch_bgr[:, :, 2].astype(np.int16)

    # Yellow 'Level: XX' text mask (captures both pure yellow and anti-aliased edge pixels)
    yellow_mask = ((r > 120) & (g > 100) & (b < 80) & ((r - b) > 70)).astype(np.uint8)
    if int(np.count_nonzero(yellow_mask)) < 35:
        return None

    # 1. Verify 'Level:' prefix is present using 2x2 dilated template correlation (handles 1x and rescaled fonts)
    ph, pw = _WILD_PREFIX_DIL.shape[:2]
    tw = max(12, int(round(pw * ui_scale)))
    th = max(8, int(round(ph * ui_scale)))
    if yellow_mask.shape[0] < th or yellow_mask.shape[1] < tw + 10:
        return None

    tmpl_dil = (
        _WILD_PREFIX_DIL
        if ui_scale == 1.0
        else cv2.resize(_WILD_PREFIX_DIL, (tw, th), interpolation=cv2.INTER_LINEAR)
    )
    mask_dil = cv2.dilate(yellow_mask, np.ones((2, 2), dtype=np.uint8)).astype(np.float32)
    res = cv2.matchTemplate(mask_dil, tmpl_dil, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.62:
        return None

    # 2. Extract the 15px-tall digit strip immediately to the right of 'Level:'
    lx, ly = max_loc
    digit_x1 = min(yellow_mask.shape[1], lx + tw + max(1, int(round(3 * ui_scale))))
    digit_x2 = min(yellow_mask.shape[1], digit_x1 + max(24, int(round(34 * ui_scale))))
    digit_y1 = max(0, ly - 1)
    digit_y2 = min(yellow_mask.shape[0], ly + th + 1)

    digit_strip = yellow_mask[digit_y1:digit_y2, digit_x1:digit_x2]
    if digit_strip.size == 0:
        return None

    # Trim top/bottom empty rows of the digit strip to align with the 15px digit templates
    rows_any = np.where(digit_strip.any(axis=1))[0]
    if len(rows_any) < 8:
        return None
    digit_strip = digit_strip[rows_any[0]:rows_any[-1] + 1, :]

    # Segment horizontal column runs into 1 or 2 digits
    col_any = digit_strip.any(axis=0)
    runs = []
    in_run = False
    start = 0
    for xi, val in enumerate(col_any):
        if val and not in_run:
            in_run = True
            start = xi
        elif not val and in_run:
            in_run = False
            runs.append((start, xi))
    if in_run:
        runs.append((start, len(col_any)))

    digits = []
    min_glyph_w = max(4, int(round(5 * ui_scale)))
    for s, e in runs:
        gw = e - s
        glyph = digit_strip[:, s:e]
        if gw < min_glyph_w or int(np.count_nonzero(glyph)) < 14:
            continue
        g_norm = cv2.resize(glyph.astype(np.float32), (10, 15), interpolation=cv2.INTER_NEAREST)
        best_d = None
        best_score = -1.0
        for d, dt in _WILD_DIGIT_TMPLS.items():
            sc = float(cv2.matchTemplate(g_norm, dt, cv2.TM_CCOEFF_NORMED)[0, 0])
            if sc > best_score:
                best_score = sc
                best_d = d
        if best_d is not None and best_score >= 0.45:
            digits.append(best_d)
        if len(digits) >= 2:
            break

    if not digits:
        return None
    val = int("".join(str(d) for d in digits))
    return val if 1 <= val <= 60 else None


def update_wilderness_level_now():
    """Capture the fixed region below the minimap skull and update `_current_wild_level`."""
    global _current_wild_level, _last_wild_scan_time
    wx1, wy1, wx2, wy2 = _get_wild_level_search_box()
    w = max(16, wx2 - wx1)
    h = max(16, wy2 - wy1)
    shot = pyautogui.screenshot(region=(wx1, wy1, w, h))
    patch_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    _current_wild_level = read_wilderness_level_from_bgr(patch_bgr)
    _last_wild_scan_time = time.time()
    return _current_wild_level


def _get_logout_boxes():
    """
    Derive the exact bounding boxes for:
      1. `logout_tab_box` : The bottom-row Logout Door stone tab (directly below inventory_tag by +447px at 1.0x scale).
      2. `logout_btn_box` : The red 'Click here to logout' button inside the Logout panel
                            (offset (-87..+118, +363..+407) from inventory_tag top-left at 1.0x scale).
    """
    inv_box = clicking_areas.get("inventory_tag", BASELINE_CLICKING_AREAS["inventory_tag"])
    ix1, iy1, ix2, iy2 = inv_box
    logout_tab_box = (
        ix1,
        int(round(iy1 + 447 * ui_scale)),
        ix2,
        int(round(iy2 + 447 * ui_scale)),
    )
    # Inset the red 'Click here to logout' button box slightly so clicks always land squarely in the middle
    logout_btn_box = (
        max(0, int(round(ix1 - 65 * ui_scale))),
        max(0, int(round(iy1 + 371 * ui_scale))),
        max(1, int(round(ix1 + 95 * ui_scale))),
        max(1, int(round(iy1 + 399 * ui_scale))),
    )
    return logout_tab_box, logout_btn_box


@timing_decorator
def emergency_logout(source="manual"):
    """
    Ultra-fast 1-tick auto-logout for >30 Wilderness (where teleporting is blocked):
      1. Click the bottom-row Logout door tab (or press its hotkey / click directly)
      2. Immediately click the red 'Click here to logout' button with minimal delay
    """
    global clicking, _combo_dwell_pause_until
    clicking = False
    if getattr(automine, "running", False):
        automine.running = False
        automine.status_text = "OFF"
    if getattr(autowoodcut, "running", False):
        autowoodcut.running = False
        autowoodcut.status_text = "OFF"
    if getattr(autofish, "running", False):
        autofish.running = False
        autofish.status_text = "OFF"
    _combo_dwell_pause_until = time.time() + 0.8

    logout_tab_box, logout_btn_box = _get_logout_boxes()
    fast_click_spot(logout_tab_box)
    time.sleep(random.uniform(0.025, 0.038))
    fast_click_spot(logout_btn_box)
    print(f"[Logout] Emergency AUTO-LOGOUT triggered in >30 Wilderness (Wild={_current_wild_level}, source={source})!")

# Toggleable 7x4 inventory detection debug map state (toggled via F7)
debug_inventory_detection = False
_debug_inv_force_once = False
_debug_inv_last_print_time = 0.0


def _get_gmaul_templates():
    """
    Load and cache both the BGR template and the binary foreground silhouette mask of granite_maul.png.
    The binary silhouette mask matches 100% identically whether the Granite Maul is highlighted
    (RuneLite Inventory Tags Outline/Fill of any color) or unhighlighted.
    """
    key = ("gmaul_tmpls", ui_scale)
    if key in _template_cache:
        return _template_cache[key]
    raw = cv2.imread(GMAUL_TEMPLATE_PATH, cv2.IMREAD_COLOR)
    if raw is None:
        return None
    trimmed = auto_trim_crop(raw, margin=2)
    if ui_scale != 1.0:
        th, tw = trimmed.shape[:2]
        rw = max(4, int(round(tw * ui_scale)))
        rh = max(4, int(round(th * ui_scale)))
        trimmed = cv2.resize(
            trimmed, (rw, rh), interpolation=cv2.INTER_AREA if ui_scale < 1.0 else cv2.INTER_LINEAR
        )
    # Build binary silhouette mask (1.0 for item pixels, 0.0 for brown inventory background)
    bg = trimmed[0, 0].astype(np.int16)
    diff = np.abs(trimmed.astype(np.int16) - bg).max(axis=2)
    sil_mask = (diff > 15).astype(np.float32)

    _template_cache[key] = (trimmed, sil_mask)
    return trimmed, sil_mask


def _find_gmaul_box_in_bgr(inv_bgr, ux1, uy1, threshold=0.80):
    """
    Locate the Granite Maul inside an inventory grid BGR image whether it is
    unhighlighted OR highlighted (tagged with RuneLite Inventory Tags Outline/Fill).
    """
    tmpls = _get_gmaul_templates()
    if tmpls is None or inv_bgr is None or inv_bgr.size == 0:
        return None
    bgr_tmpl, sil_tmpl = tmpls
    ih, iw = inv_bgr.shape[:2]
    th, tw = bgr_tmpl.shape[:2]
    if ih < th or iw < tw:
        return None

    # 1. Direct BGR template match (for unhighlighted Granite Maul)
    res_bgr = cv2.matchTemplate(inv_bgr, bgr_tmpl, cv2.TM_CCOEFF_NORMED)
    _, bgr_val, _, bgr_loc = cv2.minMaxLoc(res_bgr)

    # 2. Binary foreground silhouette match (matches highlighted/tagged Granite Maul of any color)
    b = inv_bgr[:, :, 0].astype(np.int16)
    g = inv_bgr[:, :, 1].astype(np.int16)
    r = inv_bgr[:, :, 2].astype(np.int16)
    inv_sil = ((np.abs(b - 41) > 15) | (np.abs(g - 53) > 15) | (np.abs(r - 62) > 15)).astype(np.float32)
    res_sil = cv2.matchTemplate(inv_sil, sil_tmpl, cv2.TM_CCOEFF_NORMED)
    _, sil_val, _, sil_loc = cv2.minMaxLoc(res_sil)

    if bgr_val >= threshold and bgr_val >= sil_val:
        best_loc = bgr_loc
    elif sil_val >= 0.82:
        best_loc = sil_loc
    else:
        return None

    cx = int(round(ux1 + best_loc[0] + tw / 2.0))
    cy = int(round(uy1 + best_loc[1] + th / 2.0))
    hw = max(5, int(round(8 * ui_scale)))
    hh = max(5, int(round(8 * ui_scale)))
    return (max(0, cx - hw), max(0, cy - hh), cx + hw, cy + hh)


def classify_combo_eat_slot(slot_bgr, threshold=0.82):
    """
    Classify a single inventory slot BGR patch into ('hard_food', 'brew', or 'karambwan').
    Uses yellow-liquid pre-filtering so brew vs non-brew templates never cross-check unnecessarily.
    Returns (category, item_name, doses, confidence) or None.
    """
    if slot_bgr is None or slot_bgr.size == 0:
        return None

    sh, sw = slot_bgr.shape[:2]
    b = slot_bgr[:, :, 0].astype(np.int16)
    g = slot_bgr[:, :, 1].astype(np.int16)
    r = slot_bgr[:, :, 2].astype(np.int16)

    # Fast skip for empty brown stone inventory slots (~BGR 41, 53, 62)
    fg_mask = (np.abs(b - 41) > 15) | (np.abs(g - 53) > 15) | (np.abs(r - 62) > 15)
    if int(np.count_nonzero(fg_mask)) < max(40, int(round(80 * (ui_scale ** 2)))):
        return None

    # Check if the slot has Saradomin brew bright yellow liquid
    yellow_mask = (r >= 155) & (g >= 155) & (b <= 110) & ((r - b) >= 65) & (np.abs(r - g) <= 40)
    min_yellow = max(35, int(round(90 * (ui_scale ** 2))))
    has_brew_yellow = int(np.count_nonzero(yellow_mask)) >= min_yellow

    candidate_categories = ("brew",) if has_brew_yellow else ("hard_food", "karambwan")

    best_cat = None
    best_name = None
    best_doses = 1
    best_val = -1.0

    for category in candidate_categories:
        for item_name, tmpl_path, doses in COMBO_FOOD_TEMPLATES.get(category, ()):
            tmpl = get_cached_template(tmpl_path, color=True)
            if tmpl is None:
                continue
            th, tw = tmpl.shape[:2]
            if sh < th or sw < tw:
                continue
            res = cv2.matchTemplate(slot_bgr, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            if max_val >= threshold and max_val > best_val:
                best_val = max_val
                best_cat = category
                best_name = item_name
                best_doses = doses

    if best_cat is not None:
        return best_cat, best_name, best_doses, best_val
    return None


def has_cached_combo_food():
    """Return True if at least one hard_food, brew, or karambwan is currently in _combo_eat_cache."""
    with _combo_cache_lock:
        return any(bool(_combo_eat_cache.get(cat)) for cat in ("hard_food", "brew", "karambwan"))


def _short_item_label(item_name):
    return (
        item_name.replace("saradomin_", "")
        .replace("blighted_", "bl_")
        .replace("anglerfish", "angler")
        .replace("manta_ray", "manta")
        .replace("karambwan", "karamb")
    )


def update_combo_eat_cache_from_bgr(inv_bgr, ux1, uy1, inventory_open=False, current_hp=None, threshold=0.80):
    """
    Match all food/brew/karambwan templates across the FULL padded inventory BGR image (preventing
    wide items like Shark and Karambwan from ever being clipped by shifted slot borders), map each
    match back to (row, col), and center its click_box on the true matched sprite center.
    Also prints a 7x4 visual inventory detection map when debug_inventory_detection (F7) is enabled.
    """
    global _combo_cache_initialized, _cached_gmaul_box, _debug_inv_force_once, _debug_inv_last_print_time
    if inv_bgr is None or inv_bgr.size == 0:
        return 0

    ih, iw = inv_bgr.shape[:2]
    lx1, ly1, lx2, ly2 = clicking_areas["last_inventory_spot"]
    col3_cx = (lx1 + lx2) / 2.0
    row6_cy = (ly1 + ly2) / 2.0
    step_x = 63.0 * ui_scale
    step_y = 54.0 * ui_scale
    col0_cx = col3_cx - 3.0 * step_x
    row0_cy = row6_cy - 6.0 * step_y

    tol_x = max(16, int(round(24 * ui_scale)))
    tol_y = max(14, int(round(20 * ui_scale)))
    click_hw = max(6, int(round(11 * ui_scale)))
    click_hh = max(6, int(round(10 * ui_scale)))

    # Best match above threshold per (row, col): (val, cat, item_name, doses, click_box)
    slot_matches = {}
    # Best sub-threshold score per (row, col) for debug visibility: (val, item_name)
    slot_sub_best = {}

    for category, tmpl_list in COMBO_FOOD_TEMPLATES.items():
        for item_name, tmpl_path, doses in tmpl_list:
            tmpl = get_cached_template(tmpl_path, color=True)
            if tmpl is None:
                continue
            th, tw = tmpl.shape[:2]
            if ih < th or iw < tw:
                continue
            res = cv2.matchTemplate(inv_bgr, tmpl, cv2.TM_CCOEFF_NORMED)
            rh, rw = res.shape[:2]

            for row in range(7):
                exp_cy = (row0_cy + row * step_y) - uy1
                exp_ly = int(round(exp_cy - th / 2.0))
                ry1 = max(0, exp_ly - tol_y)
                ry2 = min(rh, exp_ly + tol_y + 1)
                if ry1 >= ry2:
                    continue
                for col in range(4):
                    exp_cx = (col0_cx + col * step_x) - ux1
                    exp_lx = int(round(exp_cx - tw / 2.0))
                    rx1 = max(0, exp_lx - tol_x)
                    rx2 = min(rw, exp_lx + tol_x + 1)
                    if rx1 >= rx2:
                        continue

                    sub = res[ry1:ry2, rx1:rx2]
                    _, max_val, _, max_loc = cv2.minMaxLoc(sub)

                    # Reject non-yellow potions (Super Restore, Ranging, Super Combat) from matching Saradomin Brew
                    # Inspect only the lower 2/3 of the bottle (below the tan cork) for bright yellow brew liquid
                    if category == "brew" and max_val >= 0.45:
                        bx1 = rx1 + max_loc[0]
                        by1 = ry1 + max_loc[1]
                        bottle_bgr = inv_bgr[by1 + th // 3:by1 + th, bx1:bx1 + tw]
                        pb = bottle_bgr[:, :, 0].astype(np.int16)
                        pg = bottle_bgr[:, :, 1].astype(np.int16)
                        pr = bottle_bgr[:, :, 2].astype(np.int16)
                        yellow_px = (pr >= 155) & (pg >= 155) & (pb <= 110) & ((pr - pb) >= 65) & (np.abs(pr - pg) <= 45)
                        min_y_px = max(16, int(round((26 if doses == 1 else 55) * (ui_scale ** 2))))
                        if int(np.count_nonzero(yellow_px)) < min_y_px:
                            continue

                    prev_sub = slot_sub_best.get((row, col))
                    if prev_sub is None or max_val > prev_sub[0]:
                        slot_sub_best[(row, col)] = (max_val, item_name)

                    if max_val >= threshold:
                        prev = slot_matches.get((row, col))
                        if prev is None or max_val > prev[0]:
                            true_cx = int(round(ux1 + rx1 + max_loc[0] + tw / 2.0))
                            true_cy = int(round(uy1 + ry1 + max_loc[1] + th / 2.0))
                            cbox = (
                                max(0, true_cx - click_hw),
                                max(0, true_cy - click_hh),
                                true_cx + click_hw,
                                true_cy + click_hh,
                            )
                            slot_matches[(row, col)] = (max_val, category, item_name, doses, cbox)

    new_queues = {"hard_food": [], "brew": [], "karambwan": []}
    for row in range(7):
        for col in range(4):
            m = slot_matches.get((row, col))
            if m is not None:
                _, cat, item_name, doses, cbox = m
                new_queues[cat].append([row, col, cbox, item_name, doses])

    total_found = sum(len(q) for q in new_queues.values())

    gmaul_box = _find_gmaul_box_in_bgr(inv_bgr, ux1, uy1)
    if gmaul_box is not None:
        with _combo_cache_lock:
            _cached_gmaul_box = gmaul_box

    if total_found > 0 or inventory_open:
        with _combo_cache_lock:
            for cat in ("hard_food", "brew", "karambwan"):
                _combo_eat_cache[cat] = new_queues[cat]
            _combo_cache_initialized = True

    # Print 7x4 inventory detection debug map when toggled ON (F7)
    now = time.time()
    if debug_inventory_detection and (_debug_inv_force_once or (now - _debug_inv_last_print_time) >= 1.5):
        _debug_inv_force_once = False
        _debug_inv_last_print_time = now

        gmaul_rc = None
        if gmaul_box is not None:
            gcx = (gmaul_box[0] + gmaul_box[2]) / 2.0
            gcy = (gmaul_box[1] + gmaul_box[3]) / 2.0
            gc = int(round((gcx - col0_cx) / step_x))
            gr = int(round((gcy - row0_cy) / step_y))
            if 0 <= gr < 7 and 0 <= gc < 4:
                gmaul_rc = (gr, gc)

        slots_grid = {(r, c): dbox for r, c, dbox, _ in get_inventory_slot_boxes(zigzag=False, detect_hw_base=25, detect_hh_base=23)}
        hp_str = f"{current_hp:.1f}" if current_hp is not None else "N/A"
        lines = [
            f"\n==================== [InvDebug] 7x4 Inventory Map (HP={hp_str}, inv_open={inventory_open}) ===================="
        ]
        for row in range(7):
            cells = []
            for col in range(4):
                m = slot_matches.get((row, col))
                if m is not None:
                    val, _, iname, _, _ = m
                    cell = f"{_short_item_label(iname)}:{val:.2f}"
                elif gmaul_rc == (row, col):
                    cell = "gmaul"
                else:
                    dx1, dy1, dx2, dy2 = slots_grid[(row, col)]
                    sy1 = max(0, dy1 - uy1)
                    sy2 = min(ih, dy2 - uy1)
                    sx1 = max(0, dx1 - ux1)
                    sx2 = min(iw, dx2 - ux1)
                    s_bgr = inv_bgr[sy1:sy2, sx1:sx2]
                    tag_found = None
                    for st in ("mage", "range", "melee", "melee_weapon", "spec"):
                        if is_slot_tagged_color(s_bgr, st):
                            tag_found = "mel_wpn" if st == "melee_weapon" else st
                            break
                    if tag_found is not None:
                        cell = f"[tag:{tag_found}]"
                    else:
                        # Check if slot is non-empty brown stone
                        sb = s_bgr[:, :, 0].astype(np.int16)
                        sg = s_bgr[:, :, 1].astype(np.int16)
                        sr = s_bgr[:, :, 2].astype(np.int16)
                        fg = int(np.count_nonzero((np.abs(sb - 41) > 15) | (np.abs(sg - 53) > 15) | (np.abs(sr - 62) > 15)))
                        sub_info = slot_sub_best.get((row, col))
                        if fg >= max(40, int(round(80 * (ui_scale ** 2)))) and sub_info and sub_info[0] >= 0.45:
                            cell = f"?{_short_item_label(sub_info[1])}:{sub_info[0]:.2f}"
                        else:
                            cell = "."
                cells.append(f"{cell:<14}")
            lines.append(f"  Row {row}: | " + " | ".join(cells) + " |")

        with _combo_cache_lock:
            hf_n = len(_combo_eat_cache.get("hard_food", []))
            br_n = len(_combo_eat_cache.get("brew", []))
            ka_n = len(_combo_eat_cache.get("karambwan", []))
        lines.append(
            f"  Cached Queues -> hard_food: {hf_n} | brew: {br_n} | karambwan: {ka_n} | gmaul: {gmaul_box}"
        )
        lines.append("=" * 92)
        print("\n".join(lines))

    return total_found


def toggle_inventory_debug(e):
    """F7: Toggle the live 7x4 inventory detection debug printout ON/OFF."""
    global debug_inventory_detection, _debug_inv_force_once
    if e.event_type == keyboard.KEY_DOWN:
        debug_inventory_detection = not debug_inventory_detection
        if debug_inventory_detection:
            _debug_inv_force_once = True
            print("[InvDebug] Inventory detection debug ENABLED (printing every 1.5s; press F7 to disable).")
            threading.Thread(
                target=refresh_combo_eat_cache_now,
                kwargs={"check_auto_eat": True},
                daemon=True,
            ).start()
        else:
            print("[InvDebug] Inventory detection debug DISABLED.")


def _get_hp_bar_box():
    """
    Return the (x1, y1, x2, y2) bounding box of the left-pillar RuneLite HP status bar,
    derived directly from clicking_areas['inventory_tag'] (offset (-148..-136, +53..+426) at 1.0x scale).
    """
    it = clicking_areas.get("inventory_tag")
    if isinstance(it, tuple) and len(it) == 4:
        ix, iy = it[0], it[1]
        return (
            max(0, int(round(ix - 148 * ui_scale))),
            max(0, int(round(iy + 53 * ui_scale))),
            max(1, int(round(ix - 136 * ui_scale))),
            max(1, int(round(iy + 426 * ui_scale))),
        )
    return searching_areas.get("hp_bar", (1800, 927, 1812, 1300))


def read_hp_from_bar(strip_bgr):
    """
    Estimate current HP (0.0..99.0) from the vertical RuneLite left-pillar HP status bar strip.
    Returns None if the status bar is not visible on screen (e.g. another window covers OSRS).
    """
    if strip_bgr is None or strip_bgr.size == 0:
        return None
    h, w = strip_bgr.shape[:2]
    if h < 40 or w < 4:
        return None

    b = strip_bgr[:, :, 0].astype(np.int16)
    g = strip_bgr[:, :, 1].astype(np.int16)
    r = strip_bgr[:, :, 2].astype(np.int16)

    # Filled HP row: bright red (R >= 90, R - B >= 50) or poison/venom green (G >= 75, G - B >= 35)
    filled_px = ((r >= 90) & ((r - b) >= 50)) | ((g >= 75) & ((g - b) >= 35))
    # Unfilled background row: dark charcoal (~BGR 20, 25, 29)
    unfilled_px = (r <= 48) & (g <= 48) & (b <= 48)

    # Inspect the lower 80% of the bar (below the heart icon and numeric digits, covering 0..79 HP)
    y_start = int(round(h * 0.20))
    lower_filled = filled_px[y_start:, :].mean(axis=1) >= 0.6
    lower_unfilled = unfilled_px[y_start:, :].mean(axis=1) >= 0.6

    # Validate that this strip is genuinely the OSRS status bar and player has > 0 HP
    if float(np.mean(lower_filled | lower_unfilled)) < 0.85 or not np.any(lower_filled[-8:]):
        return None

    unfilled_rows = np.where(~lower_filled)[0]
    if len(unfilled_rows) == 0:
        return 96.0
    first_filled_y = y_start + int(unfilled_rows[-1]) + 1
    filled_height = max(0, h - first_filled_y)
    return round(99.0 * filled_height / float(h), 1)


def _is_inventory_tab_selected_in_bgr(full_bgr, ux1, uy1):
    """
    Check if the Inventory tab is currently selected by inspecting the stone background strips
    on the left and right edges of clicking_areas['inventory_tag'] (outside the brown backpack icon).
    Unselected stone is neutral grey (B>=45, R-B<=16); selected stone is crimson red (B<=32, R-B>=22).
    """
    tag_box = clicking_areas.get("inventory_tag")
    if not (isinstance(tag_box, tuple) and len(tag_box) == 4):
        return False
    pad_x = max(5, int(round(8 * ui_scale)))
    sx1 = max(ux1, tag_box[0] - pad_x)
    sy1 = max(uy1, tag_box[1] + 4)
    sx2 = min(ux1 + full_bgr.shape[1], tag_box[2] + pad_x)
    sy2 = min(uy1 + full_bgr.shape[0], tag_box[3] - 4)
    patch = full_bgr[sy1 - uy1:sy2 - uy1, sx1 - ux1:sx2 - ux1]
    if patch.size == 0 or patch.shape[0] < 8 or patch.shape[1] < pad_x * 2 + 4:
        return False
    edges = np.concatenate([patch[:, :pad_x, :], patch[:, -pad_x:, :]], axis=1)
    b = edges[:, :, 0].astype(np.int16)
    r = edges[:, :, 2].astype(np.int16)
    crimson_stone = (r >= 45) & (b <= 34) & ((r - b) >= 22)
    return float(np.mean(crimson_stone)) >= 0.45


def refresh_combo_eat_cache_now(check_auto_eat=False, force_inventory_open=False):
    """
    Capture the left-pillar HP bar + inventory tab stone + padded 28-slot inventory region in a SINGLE screenshot,
    update the pre-cached combo-eat queues, and optionally return the current HP reading.
    """
    slots = get_inventory_slot_boxes(zigzag=False, detect_hw_base=27, detect_hh_base=25)
    inv_pad = max(14, int(round(18 * ui_scale)))
    inv_x1 = max(0, min(s[2][0] for s in slots) - inv_pad)
    inv_y1 = max(0, min(s[2][1] for s in slots) - inv_pad)
    inv_x2 = max(s[2][2] for s in slots) + inv_pad
    inv_y2 = max(s[2][3] for s in slots) + inv_pad

    hx1, hy1, hx2, hy2 = _get_hp_bar_box()
    tag_box = clicking_areas.get("inventory_tag", (inv_x1, inv_y1, inv_x2, inv_y2))
    pad = max(4, int(round(6 * ui_scale)))

    if check_auto_eat:
        ux1 = min(inv_x1, hx1, max(0, tag_box[0] - pad))
        uy1 = min(inv_y1, hy1, max(0, tag_box[1] - pad))
        ux2 = max(inv_x2, hx2, tag_box[2] + pad)
        uy2 = max(inv_y2, hy2, tag_box[3] + pad)
    else:
        ux1, uy1, ux2, uy2 = inv_x1, inv_y1, inv_x2, inv_y2

    shot = pyautogui.screenshot(region=(ux1, uy1, ux2 - ux1, uy2 - uy1))
    full_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    current_hp = None
    if check_auto_eat:
        hp_strip = full_bgr[hy1 - uy1:hy2 - uy1, hx1 - ux1:hx2 - ux1]
        current_hp = read_hp_from_bar(hp_strip)
        global _last_read_hp
        _last_read_hp = current_hp

    is_inv_open = force_inventory_open or (
        current_hp is not None and _is_inventory_tab_selected_in_bgr(full_bgr, ux1, uy1)
    )

    inv_bgr = full_bgr[inv_y1 - uy1:inv_y2 - uy1, inv_x1 - ux1:inv_x2 - ux1]
    update_combo_eat_cache_from_bgr(
        inv_bgr, inv_x1, inv_y1, inventory_open=is_inv_open, current_hp=current_hp
    )

    return current_hp


def inventory_dwell_watcher_loop():
    """
    Background daemon that:
      1. Keeps the next combo-eat slots (hard_food, brew, karambwan) and Granite Maul pre-cached
      2. Monitors the left-pillar RuneLite HP bar and automatically combo-eats when HP < 50
      3. Periodically reads the Wilderness level ('Level: XX') below the minimap skull so `_current_wild_level`
         is always cached for zero-delay emergency teleport (<=30 Wild) vs auto-logout (>30 Wild).
    """
    global _auto_eat_cooldown_until
    while True:
        try:
            now = time.time()
            if now >= _combo_dwell_pause_until:
                if (now - _last_wild_scan_time) >= WILD_SCAN_INTERVAL:
                    update_wilderness_level_now()
                current_hp = refresh_combo_eat_cache_now(check_auto_eat=True)
                if (
                    current_hp is not None
                    and 0.0 < current_hp < AUTO_EAT_HP_THRESHOLD
                    and time.time() >= _auto_eat_cooldown_until
                    and (has_cached_combo_food() or not _combo_cache_initialized)
                ):
                    _auto_eat_cooldown_until = time.time() + AUTO_EAT_COOLDOWN
                    orig_x, orig_y = pyautogui.position()
                    print(f"[AutoEat] HP dropped to ~{current_hp:.0f} (< {AUTO_EAT_HP_THRESHOLD:.0f}) — triggering combo eat!")
                    combo_eat()
                    pyautogui.moveTo(orig_x, orig_y, _pause=False)
        except Exception:
            pass
        time.sleep(INVENTORY_DWELL_POLL_INTERVAL)


def _pop_next_cached_combo_targets():
    """
    Atomically pop the next (hard_food, brew, karambwan) click targets from _combo_eat_cache.
    Decrements brew dose count (4 -> 3 -> 2 -> 1 -> pop) so consecutive F8 presses stay accurate
    even before the next background dwell scan.
    """
    targets = []
    with _combo_cache_lock:
        for cat in ("hard_food", "brew", "karambwan"):
            queue = _combo_eat_cache.get(cat, [])
            if not queue:
                continue
            row, col, click_box, item_name, doses = queue[0]
            targets.append((cat, row, col, click_box, item_name))
            if cat == "brew" and doses > 1:
                queue[0][4] = doses - 1
            else:
                queue.pop(0)
    return targets


@timing_decorator
def combo_eat():
    """
    Perform a zero-screenshot 1-tick OSRS combo eat using the dwell-cached inventory slots:
      1. Click Inventory tab
      2. Click cached Standard/Heavy Food (Shark, Blighted Manta Ray, or Blighted Anglerfish)
      3. Click cached Saradomin Brew
      4. Click cached Karambwan
    """
    global _combo_dwell_pause_until

    # Do not even click the Inventory tab if the cache is already initialized and empty
    if _combo_cache_initialized and not has_cached_combo_food():
        print("[ComboEat] No cached food, brew, or karambwan remaining — skipping.")
        return 0

    # Pause background dwell scanner briefly while clicking + 1 tick (0.6s) so consumed slots update cleanly
    _combo_dwell_pause_until = time.time() + 0.65

    # Open Inventory tab immediately
    fast_click_spot(clicking_areas["inventory_tag"])

    # Fallback only if F8/AutoEat runs before the background dwell scanner has ever seen the inventory
    if not _combo_cache_initialized:
        time.sleep(random.uniform(0.05, 0.065))
        refresh_combo_eat_cache_now(force_inventory_open=True)
    else:
        time.sleep(random.uniform(0.012, 0.02))

    targets = _pop_next_cached_combo_targets()

    clicked_items = []
    for idx, (cat, row, col, click_box, item_name) in enumerate(targets):
        if idx > 0:
            time.sleep(random.uniform(0.012, 0.02))
        fast_click_spot(click_box)
        clicked_items.append(f"{item_name}@({row},{col})")

    if clicked_items:
        print(f"[ComboEat] Ate {' -> '.join(clicked_items)}")
    else:
        print("[ComboEat] No cached food, brew, or karambwan remaining.")
    return len(clicked_items)


@timing_decorator
# @throttle
def on_f8_press(e):
    """F8: Perform 1-tick Combo Eat (Inventory -> Hard food -> Brew -> Karambwan) using pre-cached slots."""
    if e.event_type == keyboard.KEY_DOWN:
        orig_x, orig_y = pyautogui.position()
        combo_eat()
        pyautogui.moveTo(orig_x, orig_y, _pause=False)


def _is_point_in_ui_panel(x, y):
    """Return True if (x, y) is inside the right-hand inventory/side panel or minimap spec orb."""
    for area_key in ("inventory_panel", "magic_panel", "spec"):
        box = searching_areas.get(area_key)
        if isinstance(box, tuple) and len(box) == 4:
            if box[0] - 25 <= x <= box[2] + 25 and box[1] - 45 <= y <= box[3] + 45:
                return True
    return False


@timing_decorator
def execute_gmaul_spec(enemy_x, enemy_y):
    """
    Immediately equip the Granite Maul from inventory and click the Spec Orb,
    then restore cursor to (enemy_x, enemy_y).
    """
    global _combo_dwell_pause_until, _cached_gmaul_box
    _combo_dwell_pause_until = time.time() + 0.5

    with _combo_cache_lock:
        gmaul_box = _cached_gmaul_box

    # Fallback scan if Granite Maul wasn't cached yet
    if gmaul_box is None:
        slots = get_inventory_slot_boxes(zigzag=False, detect_hw_base=27, detect_hh_base=25)
        ux1 = min(s[2][0] for s in slots)
        uy1 = min(s[2][1] for s in slots)
        ux2 = max(s[2][2] for s in slots)
        uy2 = max(s[2][3] for s in slots)
        shot = pyautogui.screenshot(region=(ux1, uy1, ux2 - ux1, uy2 - uy1))
        inv_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
        gmaul_box = _find_gmaul_box_in_bgr(inv_bgr, ux1, uy1)
        if gmaul_box is not None:
            with _combo_cache_lock:
                _cached_gmaul_box = gmaul_box

    if gmaul_box is None:
        print("[Gmaul] Granite Maul not found in inventory!")
        return False

    # 1. Click Granite Maul in inventory
    fast_click_spot(gmaul_box)
    time.sleep(random.uniform(0.015, 0.025))

    # 2. Click Spec Orb to fire the instant Gmaul special attack
    fast_click_spot(clicking_areas["spec"])

    # 3. Restore cursor back onto the enemy
    pyautogui.moveTo(enemy_x, enemy_y, _pause=False)
    print(f"[Gmaul] Equipped Granite Maul at {gmaul_box} -> clicked Spec Orb!")
    return True


# Delay (in seconds) after your left-click on the enemy before equipping Granite Maul + clicking Spec Orb.
# In OSRS, switching weapons on the same 0.6s tick as clicking the enemy cancels the queued AGS spec;
# waiting ~0.42-0.48s lets the AGS spec fire on the current tick and stacks the instant Gmaul spec on the next tick.
GMAUL_POST_CLICK_DELAY = (0.07, 0.08)


def _gmaul_next_click_worker():
    """
    Wait for the user's next left mouse click on the enemy (outside the inventory/spec UI panels),
    wait GMAUL_POST_CLICK_DELAY so the initial AGS spec registers on the current tick,
    then immediately trigger execute_gmaul_spec().
    """
    global gmaul_armed
    user32 = ctypes.windll.user32

    # Wait until any currently held left mouse button is released first
    while gmaul_armed and (user32.GetAsyncKeyState(0x01) & 0x8000):
        time.sleep(0.002)

    while gmaul_armed:
        if user32.GetAsyncKeyState(0x01) & 0x8000:
            click_x, click_y = pyautogui.position()
            # Wait for left button release so OSRS cleanly registers the user's click first
            while gmaul_armed and (user32.GetAsyncKeyState(0x01) & 0x8000):
                time.sleep(0.002)
            if not gmaul_armed:
                break
            # Ignore setup clicks inside the inventory panel or spec orb so only the click on the enemy triggers Gmaul
            if _is_point_in_ui_panel(click_x, click_y):
                continue
            gmaul_armed = False
            time.sleep(random.uniform(*GMAUL_POST_CLICK_DELAY))
            execute_gmaul_spec(click_x, click_y)
            break
        time.sleep(0.002)


def on_f9_press(e):
    """F9: Arm/disarm 1-tick AGS -> Granite Maul combo on next left click on enemy."""
    global gmaul_armed
    if e.event_type == keyboard.KEY_DOWN:
        if not gmaul_armed:
            gmaul_armed = True
            threading.Thread(target=refresh_combo_eat_cache_now, daemon=True).start()
            threading.Thread(target=_gmaul_next_click_worker, daemon=True).start()
            print(
                "[Gmaul] ARMED! Upon your next left-click on the enemy, script will click Granite Maul -> Spec Orb. "
                "(Press F9 again to cancel)"
            )
        else:
            gmaul_armed = False
            print("[Gmaul] DISARMED.")


def _get_overhead_scan_region():
    """
    Return the (x, y, w, h) game viewport region to scan for the opponent's overhead protection prayer.
    When the cursor is in the 3D game viewport, scans a 340x320 box centered above the cursor;
    when the cursor is over the right-hand UI panel, scans a 520x420 box to the left of the side panel.
    """
    cx, cy = pyautogui.position()
    panel_box = searching_areas.get("inventory_panel", (1560, 1650, 1810, 2030))
    panel_left = max(400, panel_box[0] - int(round(95 * ui_scale)))
    panel_mid_y = (panel_box[1] + panel_box[3]) // 2

    if not _is_point_in_ui_panel(cx, cy) and cx < panel_left:
        w, h = int(round(340 * ui_scale)), int(round(320 * ui_scale))
        x1 = max(0, min(cx - w // 2, panel_left - w))
        y1 = max(0, cy - int(round(220 * ui_scale)))
        return (x1, y1, w, h)

    # Fallback: scan the central game viewport to the left of the side panel
    w, h = int(round(520 * ui_scale)), int(round(420 * ui_scale))
    x1 = max(0, panel_left - w - int(round(120 * ui_scale)))
    y1 = max(0, panel_mid_y - h // 2 - int(round(80 * ui_scale)))
    return (x1, y1, w, h)


def detect_enemy_overhead_prayer():
    """
    Detect the opponent's overhead protection prayer ('mage', 'range', or 'melee') inside the game viewport.
    Requires RuneLite Entity Hider ('Hide Others' = ON, 'Hide Attackers' = OFF, 'Hide Local Player 2D' = ON)
    in crowded PvP areas so only your opponent's overhead prayer icon is visible on screen.
    """
    rx, ry, rw, rh = _get_overhead_scan_region()
    if rw < 40 or rh < 40:
        return None

    shot = pyautogui.screenshot(region=(rx, ry, rw, rh))
    patch_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    # 1. Check optional user-supplied overhead templates first if present (images/overhead_mage.png, etc.)
    for style, custom_path in (
        ("mage", "images/overhead_mage.png"),
        ("range", "images/overhead_range.png"),
        ("melee", "images/overhead_melee.png"),
    ):
        if os.path.exists(custom_path):
            tmpl = get_cached_template(custom_path, color=True)
            if tmpl is not None and patch_bgr.shape[0] >= tmpl.shape[0] and patch_bgr.shape[1] >= tmpl.shape[1]:
                _, max_val, _, _ = cv2.minMaxLoc(cv2.matchTemplate(patch_bgr, tmpl, cv2.TM_CCOEFF_NORMED))
                if max_val >= 0.80:
                    return style

    # 2. Locate candidate ~28x28 circular warm beige overhead prayer badge(s) in the viewport patch
    b = patch_bgr[:, :, 0].astype(np.int16)
    g = patch_bgr[:, :, 1].astype(np.int16)
    r = patch_bgr[:, :, 2].astype(np.int16)

    # OSRS overhead prayer circle background is warm beige/tan (~BGR 125, 165, 195)
    beige_mask = (
        (r >= 165) & (r <= 225)
        & (g >= 140) & (g <= 198)
        & (b >= 95) & (b <= 155)
        & ((r - b) >= 40) & ((r - b) <= 95)
        & ((r - g) >= 10) & ((r - g) <= 45)
    ).astype(np.uint8)

    kernel = np.ones((5, 5), dtype=np.uint8)
    closed = cv2.morphologyEx(beige_mask, cv2.MORPH_CLOSE, kernel)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(closed)

    min_area = max(90, int(round(140 * (ui_scale ** 2))))
    max_area = max(900, int(round(1600 * (ui_scale ** 2))))
    half_box = max(14, int(round(18 * ui_scale)))

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if area < min_area or area > max_area:
            continue
        # Overhead badge is roughly circular/square (aspect ratio between 0.6 and 1.65)
        if bw < 14 or bh < 14 or (bw / float(bh)) < 0.6 or (bw / float(bh)) > 1.65:
            continue

        cx_i, cy_i = int(round(centroids[i][0])), int(round(centroids[i][1]))
        x1 = max(0, cx_i - half_box)
        y1 = max(0, cy_i - half_box)
        x2 = min(patch_bgr.shape[1], cx_i + half_box)
        y2 = min(patch_bgr.shape[0], cy_i + half_box)

        sub_b = b[y1:y2, x1:x2]
        sub_g = g[y1:y2, x1:x2]
        sub_r = r[y1:y2, x1:x2]

        # A. Protect from Missiles ('range'): vivid green arrow fletching inside the beige circle
        green_fletch = (sub_g >= 105) & (sub_r <= 58) & (sub_b <= 42) & ((sub_g - sub_r) >= 55)
        if int(np.count_nonzero(green_fletch)) >= max(6, int(round(9 * (ui_scale ** 2)))):
            return "range"

        # B. Protect from Magic ('mage'): bright red-orange blast core + yellow ring inside the beige circle
        red_blast = (sub_r >= 195) & (sub_g <= 62) & (sub_b <= 38) & ((sub_r - sub_g) >= 140)
        yellow_ring = (sub_r >= 205) & (sub_g >= 175) & (sub_b <= 45)
        if (
            int(np.count_nonzero(red_blast)) >= max(7, int(round(10 * (ui_scale ** 2))))
            and int(np.count_nonzero(yellow_ring)) >= max(6, int(round(8 * (ui_scale ** 2))))
        ):
            return "mage"

        # C. Protect from Melee ('melee'): neutral silver sword blade + bright yellow crossguard
        silver_blade = (
            (sub_r >= 105) & (sub_r <= 225)
            & (np.abs(sub_r - sub_g) <= 14)
            & (np.abs(sub_g - sub_b) <= 14)
        )
        if (
            int(np.count_nonzero(silver_blade)) >= max(10, int(round(14 * (ui_scale ** 2))))
            and int(np.count_nonzero(yellow_ring)) >= max(5, int(round(7 * (ui_scale ** 2))))
        ):
            return "melee"

    return None


def auto_overhead_watcher_loop():
    """
    Background loop that monitors the opponent's overhead protection prayer and automatically
    switches your offensive gear/style (Numpad 1 Mage / Numpad 2 Range / Numpad 3 Melee) whenever the opponent
    prays against your currently equipped style.
    """
    global auto_overhead_watching
    last_seen_prayer = None
    consecutive_count = 0
    cooldown_until = 0.0

    while auto_overhead_watching:
        try:
            now = time.time()
            if now >= _combo_dwell_pause_until and now >= cooldown_until and not gmaul_armed:
                detected = detect_enemy_overhead_prayer()
                if detected is not None and detected == last_seen_prayer:
                    consecutive_count += 1
                else:
                    last_seen_prayer = detected
                    consecutive_count = 1 if detected is not None else 0

                # Require 2 consecutive detections (~120ms apart) and only switch if opponent prays against our current style
                if consecutive_count >= 2 and detected == current_equipped_style:
                    consecutive_count = 0
                    time.sleep(random.uniform(0.18, 0.28))
                    if not auto_overhead_watching or time.time() < _combo_dwell_pause_until:
                        continue
                    if detected == "mage":
                        print("[AutoStyle] Opponent praying Magic against our Mage -> switching to Range (Numpad 2)!")
                        execute_range_switch()
                    elif detected == "range":
                        print("[AutoStyle] Opponent praying Missiles against our Range -> switching to Mage (Numpad 1)!")
                        execute_mage_switch()
                    elif detected == "melee":
                        print("[AutoStyle] Opponent praying Melee against our Melee -> switching to Range (Numpad 2)!")
                        execute_range_switch()
                    cooldown_until = time.time() + AUTO_STYLE_SWITCH_COOLDOWN
        except Exception as exc:
            print(f"[AutoStyle] Watcher error: {exc}")

        time.sleep(OVERHEAD_POLL_INTERVAL)


def toggle_auto_overhead_watcher(e):
    """Toggle the Automatic Opponent Overhead Prayer -> Style Switcher on '`' (backtick/tilde) press."""
    global auto_overhead_watching, auto_overhead_thread
    if e.event_type == keyboard.KEY_DOWN:
        if not auto_overhead_watching:
            auto_overhead_watching = True
            auto_overhead_thread = threading.Thread(target=auto_overhead_watcher_loop, daemon=True)
            auto_overhead_thread.start()
            print(
                f"[AutoStyle] ARMED (current_style='{current_equipped_style}'). "
                "Watching opponent overhead prayer to auto-switch Numpad 1/2. Press '`' to disarm."
            )
        else:
            auto_overhead_watching = False
            print("[AutoStyle] DISARMED.")
    
def fast_click_spot(area):
    """Click a spot with minimal hover delay so OSRS registers the cursor position before clicking."""
    spot = weighted_random_point_in_area(area)
    pyautogui.moveTo(spot[0], spot[1], _pause=False)
    time.sleep(random.uniform(0.025, 0.035))
    pyautogui.click(spot[0], spot[1], _pause=False)


@timing_decorator
def emergency_teleport(source="manual"):
    """
    Emergency escape (triggered by Esc or F11 Wilderness Player Alarm):
      - If Wilderness level is > 30 (where teleporting is impossible): immediately executes
        ultra-fast 1-tick Auto-Logout (clicks Logout Door tab -> clicks 'Click here to logout' button).
      - If Wilderness level is <= 30 (or outside the Wilderness): clicks Inventory tab + teleport item
        (last inventory slot), then enables Protect Item prayer.
    """
    global clicking, _combo_dwell_pause_until
    clicking = False
    if getattr(automine, "running", False):
        automine.running = False
        automine.status_text = "OFF"
    if getattr(autowoodcut, "running", False):
        autowoodcut.running = False
        autowoodcut.status_text = "OFF"
    if getattr(autofish, "running", False):
        autofish.running = False
        autofish.status_text = "OFF"

    # Use pre-cached Wilderness level for zero screenshot latency; only do a quick 10ms read if never scanned yet
    wild_lvl = _current_wild_level
    if wild_lvl is None and (time.time() - _last_wild_scan_time) > 2.5:
        try:
            wild_lvl = update_wilderness_level_now()
        except Exception:
            wild_lvl = None

    if wild_lvl is not None and wild_lvl > 30:
        emergency_logout(source=source)
        return

    _combo_dwell_pause_until = time.time() + 0.6
    fast_click_spot(clicking_areas["inventory_tag"])
    time.sleep(random.uniform(0.02, 0.03))
    fast_click_spot(clicking_areas["last_inventory_spot"])

    # Switch to Prayer tab, wait for it to render, and enable Protect Item (only if not already active)
    time.sleep(random.uniform(0.03, 0.045))
    fast_click_spot(clicking_areas["prayer_tag"])
    time.sleep(random.uniform(0.065, 0.08))
    activate_prayers("prot_item")
    fast_click_spot(clicking_areas["inventory_tag"])
    print(f"[Teleport] Emergency teleport + Protect Item triggered (Wild={wild_lvl}, source={source})!")


def on_esc_press(e):
    if e.event_type == keyboard.KEY_DOWN:
        emergency_teleport(source="Esc key")


def is_alarm_flash_detected(patch_bgr):
    """
    Detect RuneLite Wilderness Player Alarm screen flash in a sampled BGR viewport patch.
    Designed for Magenta (#FF00FF) flash at >=35% opacity (recommended: 50%-75% opacity),
    and also supports solid high-opacity Red (#FF0000 at >=70% opacity).
    """
    b = patch_bgr[:, :, 0].astype(np.int16)
    g = patch_bgr[:, :, 1].astype(np.int16)
    r = patch_bgr[:, :, 2].astype(np.int16)

    # 1. Magenta (#FF00FF) flash check: high R and B, suppressed G (works down to ~35% opacity)
    magenta_mask = (r >= 95) & (b >= 95) & ((r - g) >= 65) & ((b - g) >= 65)
    if np.mean(magenta_mask) >= 0.70:
        return True

    # 2. Pure Red (#FF0000) flash fallback: very high R, very low G and B across entire patch
    red_mask = (r >= 175) & (g <= 55) & (b <= 55) & ((r - g) >= 130)
    if np.mean(red_mask) >= 0.85:
        return True

    return False


def alarm_watcher_loop():
    """Background loop that polls searching_areas['alarm_patch'] for the alarm flash."""
    global alarm_watching
    while alarm_watching:
        try:
            x1, y1, x2, y2 = searching_areas.get("alarm_patch", (1600, 920, 1640, 960))
            w = max(8, x2 - x1)
            h = max(8, y2 - y1)
            shot = pyautogui.screenshot(region=(x1, y1, w, h))
            patch_bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

            if is_alarm_flash_detected(patch_bgr):
                emergency_teleport(source="Wilderness Player Alarm")
                alarm_watching = False
                print(
                    "[Alarm] Auto-teleport triggered and DISARMED to prevent extra clicks. "
                    "Press F11 when ready to re-arm."
                )
                break
        except Exception as exc:
            print(f"[Alarm] Watcher error: {exc}")

        time.sleep(ALARM_POLL_INTERVAL)


def toggle_alarm_watcher(e):
    """Toggle the Wilderness Player Alarm auto-teleport watcher on F11 press."""
    global alarm_watching, alarm_thread
    if e.event_type == keyboard.KEY_DOWN:
        if not alarm_watching:
            alarm_watching = True
            alarm_thread = threading.Thread(target=alarm_watcher_loop, daemon=True)
            alarm_thread.start()
            print(
                f"[Alarm] Auto-teleport ARMED (monitoring patch {searching_areas.get('alarm_patch')}). "
                "Press F11 to disarm."
            )
        else:
            alarm_watching = False
            print("[Alarm] Auto-teleport DISARMED.")

def on_f12_press(e):
    if e.event_type == keyboard.KEY_DOWN:
        for _ in range(120):
            click_spot(clicking_areas["rock1"])
            time.sleep(random.uniform(2.7, 2.8))
            click_spot(clicking_areas["rock2"])
            time.sleep(random.uniform(2.7, 2.8))
            click_spot(clicking_areas["rock3"])
            time.sleep(random.uniform(2.7, 2.8))

# Define the search area for the image (x_min, y_min, x_max, y_max)
SEARCH_AREA = (500, 300, 1000, 600)  # Adjust these coordinates as needed

@timing_decorator
def find_and_click_image(image_path, search_area, fast=False):
    start_time = time.time()
    
    # Read the template image first so we can ensure search_area is at least as large as template
    before_read_time = time.time()
    template = cv2.imread(image_path, 0)
    if template is None:
        print(f"Template image not found or unreadable: {image_path}")
        return False
    # Only rescale if not already using a freshly cropped anchor from ANCHORS_DIR
    if ui_scale != 1.0 and not str(image_path).startswith(ANCHORS_DIR):
        th, tw = template.shape[:2]
        rw = max(4, int(round(tw * ui_scale)))
        rh = max(4, int(round(th * ui_scale)))
        template = cv2.resize(
            template, (rw, rh), interpolation=cv2.INTER_AREA if ui_scale < 1.0 else cv2.INTER_LINEAR
        )
    after_read_time = time.time()

    # Ensure search area is at least as large as the template to prevent OpenCV assertion errors
    x_min, y_min, x_max, y_max = search_area
    th, tw = template.shape[:2]
    region_w = max(x_max - x_min, tw + 2)
    region_h = max(y_max - y_min, th + 2)

    # Take a screenshot of only the search area
    screenshot = pyautogui.screenshot(region=(x_min, y_min, region_w, region_h))
    screenshot = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
    # Perform template matching
    result = cv2.matchTemplate(cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY), template, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    match_time = time.time()
    # If the image is found (you can adjust the threshold)
    if max_val > 0.8:
        # Calculate the center and dimensions of the found image
        h, w = template.shape
        center_x = x_min + max_loc[0] + w // 2
        center_y = y_min + max_loc[1] + h // 2
        
        # Define the area of the found image
        image_area = (x_min + max_loc[0], y_min + max_loc[1], 
                        x_min + max_loc[0] + w, y_min + max_loc[1] + h)
        
        # Get a weighted random point within the image area
        click_x, click_y = weighted_random_point_in_area(image_area)

        if fast:
            pyautogui.moveTo(click_x, click_y, _pause=False)
            pre_click_time = time.time()
            pyautogui.click(click_x, click_y, _pause=False)
        else:
            # Move the mouse to the point (this initiates the hover)
            pyautogui.moveTo(click_x, click_y)
            
            # Wait for 0.05 seconds
            time.sleep(random.uniform(0.11, 0.125))

            pre_click_time = time.time()
            # Click on the weighted random point
            pyautogui.click(click_x, click_y)
        
        end_time = time.time()
        print(f"Image found and clicked in {(end_time - start_time) * 1000:.2f} ms. max_val is {max_val}. start-before = {before_read_time-start_time} imageread= {after_read_time-before_read_time} matchtime {match_time -after_read_time} click time = {end_time-pre_click_time} end-after {end_time-after_read_time}")
        return image_area
    else:
        print(f"Image not found (or prayer already active) in the search area, max value is {max_val:.3f}")
        return None

def random_point_near(x, y, max_distance):
    if random.random() < 0.99:  # 75% chance of not shifting
        return (x, y)
    return (
        x + random.randint(-max_distance, max_distance),
        y + random.randint(-max_distance, max_distance)
    )

def stop_clicking():
    global clicking, click_count, click_thread
    clicking = False
    if click_thread and click_thread.is_alive():
        click_thread.join()
    print(f"\nDouble-clicking stopped after {click_count} clicks.")
    click_thread = None

def double_click_task():
    global clicking, click_count, initial_point, progress_bar
    
    click_x, click_y = initial_point
    
    # Initialize the progress bar
    progress_bar = tqdm(total=30, desc="Double-clicking", unit="clicks")
    
    while clicking and click_count < 30:
        # Calculate new click point (75% chance of no shift, 25% chance of max 3 pixels shift)
        click_x, click_y = random_point_near(click_x, click_y, 3)
        
        # Ensure the new point is within 10 pixels of the initial point
        click_x = max(initial_point[0] - 10, min(initial_point[0] + 10, click_x))
        click_y = max(initial_point[1] - 10, min(initial_point[1] + 10, click_y))
        pyautogui.moveTo(click_x, click_y)
        
        # Wait for 0.05 seconds
        time.sleep(random.uniform(0.11, 0.125))
        # Perform double click
        pyautogui.click(click_x, click_y)
        pyautogui.click(click_x, click_y)
        click_count += 1
        
        # Update the progress bar
        progress_bar.update(1)
        
        # Wait for random interval between 590 and 610 ms
        time.sleep(random.uniform(0.100, 0.110))
    
    # Close the progress bar
    progress_bar.close()

    # Call stop_clicking() to ensure proper cleanup
    stop_clicking()

def toggle_clicking(e):
    global clicking, click_count, initial_point, click_thread
    
    if e.event_type == keyboard.KEY_DOWN:
        if not clicking:
            # Start clicking
            clicking = True
            click_count = 0
            initial_point = pyautogui.position()
            click_thread = threading.Thread(target=double_click_task)
            click_thread.start()
            print("Double-clicking started.")
        else:
            # Stop clicking
            stop_clicking()


def wait_for_menu_and_calibrate():
    """
    Background startup task: if the script is launched while VSCode or another window is focused,
    poll lightly for the OSRS side-panel menu (tab stones) to appear on screen.
    As soon as you switch to the RuneLite screen, it clicks the Prayer tab and runs the full calibration.
    """
    global _combo_dwell_pause_until
    fast_scales = [ui_scale] if ui_scale == 1.0 else [ui_scale, 1.0]
    menu_anchors = [
        ("prayer_tag", os.path.join(ANCHORS_DIR, "prayer_tag.png")),
        ("inventory_tag", os.path.join(ANCHORS_DIR, "inventory_tag.png")),
        ("magic_tag", os.path.join(ANCHORS_DIR, "magic_tag.png")),
        ("prot_mage", "images/protect_from_mage.png"),
    ]
    loaded_tmpls = []
    for name, path in menu_anchors:
        if os.path.exists(path):
            t = cv2.imread(path, 0)
            if t is not None:
                loaded_tmpls.append((name, t))

    printed_waiting = False
    while True:
        screenshot_pil = pyautogui.screenshot()
        screen_gray = cv2.cvtColor(np.array(screenshot_pil), cv2.COLOR_RGB2GRAY)

        menu_visible = False
        for name, tmpl in loaded_tmpls:
            if match_template_multiscale(screen_gray, tmpl, scales=fast_scales, threshold=0.78) is not None:
                menu_visible = True
                break

        if menu_visible:
            # Pause background dwell scanner while initial calibration clicks Prayer & Magic tabs
            _combo_dwell_pause_until = time.time() + 1.5
            refresh_areas(open_prayer_tab=True)
            break

        if not printed_waiting:
            print("[Startup] Waiting for OSRS RuneLite menu on screen... (Switch to RuneLite window)")
            printed_waiting = True
        time.sleep(0.25)


# Load persisted areas if available
load_areas_config()

# Physical Windows Numpad scan codes (coupled with e.is_keypad check so top-row numbers & arrow/nav keys never trigger)
NUMPAD_SCAN_CODES = {
    "numpad 0": 82,
    "numpad 1": 79,
    "numpad 2": 80,
    "numpad 3": 81,
    "numpad 4": 75,
    "numpad 5": 76,
    "numpad 6": 77,
}


def bind_numpad_key(numpad_name, callback):
    """Bind strictly to a physical Numpad key (works with NumLock ON or OFF; ignores top-row digits and arrow keys)."""
    scan_code = NUMPAD_SCAN_CODES[numpad_name]
    return keyboard.on_press_key(
        scan_code,
        lambda e: callback(e) if getattr(e, "is_keypad", False) else None,
    )


def _get_panel_left_x():
    panel_box = searching_areas.get("inventory_panel")
    if isinstance(panel_box, tuple) and len(panel_box) == 4:
        return max(400, panel_box[0] - int(round(90 * ui_scale)))
    return 1400


def _is_inventory_tab_open():
    """Return True if the OSRS Inventory tab stone is currently selected (crimson highlight)."""
    tag_box = clicking_areas.get("inventory_tag")
    if not (isinstance(tag_box, tuple) and len(tag_box) == 4):
        return True
    pad_x = max(5, int(round(8 * ui_scale)))
    ux1 = max(0, tag_box[0] - pad_x - 2)
    uy1 = max(0, tag_box[1] - 2)
    ux2 = tag_box[2] + pad_x + 2
    uy2 = tag_box[3] + 2
    shot = pyautogui.screenshot(region=(ux1, uy1, max(4, ux2 - ux1), max(4, uy2 - uy1)))
    bgr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    return _is_inventory_tab_selected_in_bgr(bgr, ux1, uy1)


def _ensure_inventory_tab_open(max_retries=2):
    """If another side-panel tab is open, click the Inventory tab stone and verify it opened."""
    if _is_inventory_tab_open():
        return True
    tag_box = clicking_areas.get("inventory_tag")
    if not (isinstance(tag_box, tuple) and len(tag_box) == 4):
        return False
    for _ in range(max_retries):
        fast_click_spot(tag_box)
        time.sleep(random.uniform(0.14, 0.22))
        if _is_inventory_tab_open():
            return True
    return _is_inventory_tab_open()


def on_f2_press(e):
    """F2: Toggle Auto-Fish (fishes nearest Shrimp/Net spot with XP drop & chat detection, Shift-drops fish when full)."""
    if e.event_type == keyboard.KEY_DOWN:
        autofish.toggle_autofish(
            get_slots_fn=get_inventory_slot_boxes,
            click_fn=fast_click_spot,
            get_panel_left_fn=_get_panel_left_x,
            get_ui_scale_fn=lambda: ui_scale,
            is_inv_open_fn=_is_inventory_tab_open,
            ensure_inv_open_fn=_ensure_inventory_tab_open,
        )


def on_f3_press(e):
    """F3: Toggle Auto-Woodcut mode between AUTO (nearest trees) and MARKED (Green trees -> Red fire tiles -> Return)."""
    if e.event_type == keyboard.KEY_DOWN:
        autowoodcut.toggle_mode()


def on_f4_press(e):
    """F4: Toggle Auto-Woodcut + Firemaking (chops nearest trees, then burns full inventory with Tinderbox)."""
    if e.event_type == keyboard.KEY_DOWN:
        autowoodcut.toggle_autowoodcut(
            get_slots_fn=get_inventory_slot_boxes,
            click_fn=fast_click_spot,
            get_panel_left_fn=_get_panel_left_x,
            get_ui_scale_fn=lambda: ui_scale,
            is_inv_open_fn=_is_inventory_tab_open,
            ensure_inv_open_fn=_ensure_inventory_tab_open,
        )


def on_f5_press(e):
    """F5: Toggle Universal Powerminer (detects Cyan Player Tile + adjacent rocks of any ore & Shift-drops ores when full)."""
    if e.event_type == keyboard.KEY_DOWN:
        automine.toggle_automine(
            get_slots_fn=get_inventory_slot_boxes,
            click_fn=fast_click_spot,
            get_panel_left_fn=_get_panel_left_x,
            get_ui_scale_fn=lambda: ui_scale,
            is_inv_open_fn=_is_inventory_tab_open,
            ensure_inv_open_fn=_ensure_inventory_tab_open,
        )


# Set up the listeners for Numpad 0-6, F4-F12, `, and Esc keys immediately (zero startup delay)
bind_numpad_key("numpad 0", on_numpad0_press)
bind_numpad_key("numpad 1", on_numpad1_press)
bind_numpad_key("numpad 2", on_numpad2_press)
bind_numpad_key("numpad 3", on_numpad3_press)
bind_numpad_key("numpad 4", on_numpad4_press)
bind_numpad_key("numpad 5", on_numpad5_press)
bind_numpad_key("numpad 6", on_numpad6_press)
keyboard.on_press_key("f2", on_f2_press)
keyboard.on_press_key("f3", on_f3_press)
keyboard.on_press_key("f4", on_f4_press)
keyboard.on_press_key("f5", on_f5_press)
keyboard.on_press_key("f6", toggle_bank_architect)
keyboard.on_press_key("f7", toggle_inventory_debug)
keyboard.on_press_key("f8", on_f8_press)
keyboard.on_press_key("f9", on_f9_press)
keyboard.on_press_key("f10", on_f10_press)
keyboard.on_press_key("f11", toggle_alarm_watcher)
keyboard.on_press_key("f12", toggle_barrage_spell)
keyboard.on_press_key("`", toggle_auto_overhead_watcher)
keyboard.on_press_key("esc", on_esc_press)
print(
    "Listening for Numpad 0 (Melee+Spec), Numpad 1-3 (Mage/Range/Melee), Numpad 4-6 (Prot Mage/Range/Melee), "
    "F2 (Auto-Fish Shrimp), F3 (WC Mode: Auto/Marked), F4 (Woodcut+FM), F5 (Auto-Mine), F6 (Bank Architect Auto-Sort), F7 (Inv Debug), F8 (Combo Eat), F9 (AGS->Gmaul), ` (Auto-Style Switch), Esc, "
    "F10 (refresh), F11 (PKer alarm), and F12 (Ice/Blood Barrage). Press Ctrl+C to exit."
)

# Watch for RuneLite menu to appear on screen, then click Prayer tab and run full calibration
threading.Thread(target=wait_for_menu_and_calibrate, daemon=True).start()

# Start background inventory dwell watcher to pre-cache combo-eat slots and monitor HP bar
threading.Thread(target=inventory_dwell_watcher_loop, daemon=True).start()


def start_always_on_top_overlay():
    """
    Launch a borderless, semi-transparent, draggable always-on-top HUD overlay window
    showing all keybinds and live toggle/status states.
    """
    try:
        root = tk.Tk()
        root.title("OSRS ClickingTools HUD")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.88)
        root.configure(bg="#14171c", highlightthickness=1, highlightbackground="#3a4150")
        root.geometry("+18+18")

        drag_state = {"x": 0, "y": 0}

        def _on_drag_start(event):
            drag_state["x"] = event.x
            drag_state["y"] = event.y

        def _on_drag_motion(event):
            nx = root.winfo_x() + (event.x - drag_state["x"])
            ny = root.winfo_y() + (event.y - drag_state["y"])
            root.geometry(f"+{nx}+{ny}")

        # Header bar (draggable)
        header = tk.Frame(root, bg="#1f242d", padx=8, pady=4)
        header.pack(fill="x")
        title_lbl = tk.Label(
            header,
            text="OSRS ClickingTools HUD  (Drag to move)",
            font=("Consolas", 9, "bold"),
            fg="#e5c07b",
            bg="#1f242d",
            anchor="w",
        )
        title_lbl.pack(side="left", fill="x", expand=True)
        for w in (header, title_lbl):
            w.bind("<ButtonPress-1>", _on_drag_start)
            w.bind("<B1-Motion>", _on_drag_motion)

        body = tk.Frame(root, bg="#14171c", padx=8, pady=6)
        body.pack(fill="both", expand=True)

        rows_spec = [
            ("style", "Style / HP", "---"),
            ("wild", "Wilderness", "---"),
            ("num0", "Numpad 0", "Melee + Spec"),
            ("num1", "Numpad 1", "Mage Switch"),
            ("num2", "Numpad 2", "Range Switch"),
            ("num3", "Numpad 3", "Melee Switch"),
            ("num4", "Numpad 4", "Prot Mage + Augury"),
            ("num5", "Numpad 5", "Prot Range"),
            ("num6", "Numpad 6", "Prot Melee"),
            ("tilde", "` (Tilde)", "Auto-Style Switch"),
            ("f2", "F2", "Auto-Fish"),
            ("f3", "F3", "WC Mode"),
            ("f4", "F4", "Woodcut + FM"),
            ("f5", "F5", "Powerminer"),
            ("f6", "F6", "Bank Architect"),
            ("f7", "F7", "Inv Debug Map"),
            ("f8", "F8", "Combo Eat"),
            ("f9", "F9", "AGS -> Gmaul"),
            ("f10", "F10", "Calibrate UI"),
            ("f11", "F11", "PKer Alarm"),
            ("f12", "F12", "Barrage Spell"),
            ("esc", "Esc", "Emergency Escape"),
        ]

        val_labels = {}
        for idx, (row_key, key_text, desc_text) in enumerate(rows_spec):
            k_lbl = tk.Label(
                body,
                text=f"{key_text:<10}",
                font=("Consolas", 9, "bold"),
                fg="#61afef",
                bg="#14171c",
                anchor="w",
            )
            k_lbl.grid(row=idx, column=0, sticky="w", padx=(0, 6), pady=1)

            v_lbl = tk.Label(
                body,
                text=desc_text,
                font=("Consolas", 9),
                fg="#abb2bf",
                bg="#14171c",
                anchor="w",
            )
            v_lbl.grid(row=idx, column=1, sticky="w", pady=1)
            val_labels[row_key] = v_lbl
            for w in (k_lbl, v_lbl):
                w.bind("<ButtonPress-1>", _on_drag_start)
                w.bind("<B1-Motion>", _on_drag_motion)

        def _refresh_hud():
            try:
                # Keep window enforced topmost above fullscreen-windowed games
                root.attributes("-topmost", True)

                hp_txt = f"{_last_read_hp:.0f}" if _last_read_hp is not None else "--"
                hp_color = "#e06c75" if (_last_read_hp is not None and _last_read_hp < AUTO_EAT_HP_THRESHOLD) else "#98c379"
                val_labels["style"].config(
                    text=f"{current_equipped_style.upper():<5} | HP: {hp_txt} (<{int(AUTO_EAT_HP_THRESHOLD)} auto)",
                    fg=hp_color,
                )

                # Wilderness Level + active Emergency Method (<=30 TELEPORT vs >30 AUTO-LOGOUT)
                is_deep_wild = _current_wild_level is not None and _current_wild_level > 30
                if _current_wild_level is None:
                    wild_txt = "Safe (Not in Wild)"
                    wild_color = "#98c379"
                    esc_method_txt = "TELEPORT + PROT ITEM"
                    esc_color = "#98c379"
                elif is_deep_wild:
                    wild_txt = f"Lvl {_current_wild_level} (>30) -> LOGOUT"
                    wild_color = "#e06c75"
                    esc_method_txt = f"AUTO-LOGOUT (Lvl {_current_wild_level})"
                    esc_color = "#e06c75"
                else:
                    wild_txt = f"Lvl {_current_wild_level} (<=30) -> TELE"
                    wild_color = "#e5c07b"
                    esc_method_txt = f"TELEPORT (Lvl {_current_wild_level})"
                    esc_color = "#e5c07b"

                val_labels["wild"].config(text=wild_txt, fg=wild_color)
                val_labels["esc"].config(text=esc_method_txt, fg=esc_color)

                # Highlight active style row (Numpad 1/2/3)
                val_labels["num1"].config(
                    text=f"Mage ({'Ice' if active_barrage_spell == 'ice_barrage' else 'Blood'})",
                    fg="#61afef" if current_equipped_style == "mage" else "#abb2bf",
                )
                val_labels["num2"].config(
                    text="Range Switch",
                    fg="#98c379" if current_equipped_style == "range" else "#abb2bf",
                )
                val_labels["num3"].config(
                    text="Melee Switch",
                    fg="#e06c75" if current_equipped_style == "melee" else "#abb2bf",
                )

                # ` Auto-Style Switch
                val_labels["tilde"].config(
                    text=f"Auto-Style: {'ON [ARMED]' if auto_overhead_watching else 'OFF'}",
                    fg="#98c379" if auto_overhead_watching else "#abb2bf",
                )

                # F2 Auto-Fish (Shrimp + Shift-drop)
                af_on = bool(getattr(autofish, "running", False))
                af_status = getattr(autofish, "status_text", "RUNNING") if af_on else "OFF"
                val_labels["f2"].config(
                    text=f"Auto-Fish:  {af_status}",
                    fg="#98c379" if af_on else "#abb2bf",
                )

                # F3 Woodcut Mode (AUTO vs MARKED G/R)
                wc_mode = getattr(autowoodcut, "mode", "auto")
                val_labels["f3"].config(
                    text=f"WC Mode:    {'MARKED (G/R)' if wc_mode == 'marked' else 'AUTO'}",
                    fg="#e5c07b" if wc_mode == "marked" else "#abb2bf",
                )

                # F4 Woodcut + Firemaking
                wc_on = bool(getattr(autowoodcut, "running", False))
                wc_status = getattr(autowoodcut, "status_text", "RUNNING") if wc_on else "OFF"
                val_labels["f4"].config(
                    text=f"Woodcut+FM: {wc_status}",
                    fg="#98c379" if wc_on else "#abb2bf",
                )

                # F5 Powerminer
                am_on = bool(getattr(automine, "running", False))
                am_status = getattr(automine, "status_text", "RUNNING") if am_on else "OFF"
                val_labels["f5"].config(
                    text=f"Powermine:  {am_status}",
                    fg="#98c379" if am_on else "#abb2bf",
                )

                # F6 Bank Architect
                ba_on = bool(getattr(bank_architect, "running", False))
                val_labels["f6"].config(
                    text=f"Bank Sort:  {'RUNNING' if ba_on else 'OFF'}",
                    fg="#98c379" if ba_on else "#abb2bf",
                )

                # F7 Inventory Debug
                val_labels["f7"].config(
                    text=f"Inv Debug:  {'ON' if debug_inventory_detection else 'OFF'}",
                    fg="#98c379" if debug_inventory_detection else "#abb2bf",
                )

                # F8 Combo Eat cached counts
                with _combo_cache_lock:
                    hf_n = len(_combo_eat_cache.get("hard_food", []))
                    br_n = sum(item[4] for item in _combo_eat_cache.get("brew", []))
                    ka_n = len(_combo_eat_cache.get("karambwan", []))
                val_labels["f8"].config(
                    text=f"Combo Eat (F:{hf_n} B:{br_n} K:{ka_n})",
                    fg="#e5c07b" if (hf_n + br_n + ka_n) > 0 else "#abb2bf",
                )

                # F9 AGS -> Gmaul
                val_labels["f9"].config(
                    text=f"AGS->Gmaul: {'ARMED!' if gmaul_armed else 'OFF'}",
                    fg="#e06c75" if gmaul_armed else "#abb2bf",
                )

                # F10 UI Scale
                val_labels["f10"].config(
                    text=f"Calibrate (scale={ui_scale:.2f}x)",
                    fg="#abb2bf",
                )

                # F11 PKer Alarm
                val_labels["f11"].config(
                    text=f"PKer Alarm: {'ARMED' if alarm_watching else 'OFF'}",
                    fg="#98c379" if alarm_watching else "#abb2bf",
                )

                # F12 Barrage Spell
                is_ice = active_barrage_spell == "ice_barrage"
                val_labels["f12"].config(
                    text=f"Spell: {'ICE BARRAGE' if is_ice else 'BLOOD BARRAGE'}",
                    fg="#56b6c2" if is_ice else "#e06c75",
                )
            except Exception:
                pass
            root.after(150, _refresh_hud)

        _refresh_hud()
        root.mainloop()
    except Exception as exc:
        print(f"[Overlay] Failed to start HUD overlay: {exc}")


# Launch the always-on-top keybind & status HUD overlay on its own daemon thread
threading.Thread(target=start_always_on_top_overlay, daemon=True).start()

# Keep the script running
keyboard.wait()
