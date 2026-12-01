import json
import math
from datetime import datetime, timezone, timedelta
from io import BytesIO
from pathlib import Path
import requests
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec
from matplotlib.colors import BoundaryNorm, ListedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# 粵港澳地區範圍 [東經 min, 東經 max, 南緯 min, 北緯 max]
LON_MIN, LON_MAX = 111.0, 116.5
LAT_MIN, LAT_MAX = 20.0, 24.5
EXTENT = [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX]
ZOOM = 7
COLOR_ID = 2     # Universal Blue
OPTIONS = "1_1"  # {smooth}_{snow}

# 澳門座標（白塊 + 白字 MACAU）
MACAU_LON, MACAU_LAT = 113.568968, 22.158936

# 顯示時區（MST / UTC+8）
DISPLAY_TZ = timezone(timedelta(hours=8))
TZ_LABEL = "MST"

# 目錄、文檔與保留時間設定
BASE_DIR = Path("radar_data")
DAY_DIR = BASE_DIR / "day"               # 存放當日（最多 1 天）雷達圖檔
DOC_2H_FILE = BASE_DIR / "doc_2h.json"     # 只保留最近 2 小時的文檔
DAY_DOC_FILE = BASE_DIR / "day_data.json"  # 存放當日（1 天內）清單的文檔
LATEST_FILE = BASE_DIR / "latest.png"

TWO_HOURS_SEC = 2 * 3600
ONE_DAY_SEC = 24 * 3600

CJK_FONTS = ["Microsoft JhengHei", "Noto Sans CJK TC", "SimHei", "PingFang HK", "Arial Unicode MS"]
PIXEL_MONO_FONTS = ["Silkscreen", "Press Start 2P", "Consolas", "Courier New", "DejaVu Sans Mono"]

plt.rcParams["font.sans-serif"] = CJK_FONTS + PIXEL_MONO_FONTS
plt.rcParams["axes.unicode_minus"] = False


def make_cjk_font_prop(size=12, weight="bold"):
    for name in CJK_FONTS:
        try:
            path = fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            if path:
                return fm.FontProperties(fname=path, size=size, weight=weight)
        except Exception:
            continue
    return fm.FontProperties(size=size, weight=weight)


def make_pixel_font_prop(size=11, weight="bold"):
    for name in PIXEL_MONO_FONTS:
        try:
            path = fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            if path:
                return fm.FontProperties(fname=path, size=size, weight=weight)
        except Exception:
            continue
    return fm.FontProperties(family="monospace", size=size, weight=weight)


# 5 ~ 75 dBZ GIS 圖例色碼錨點
GIS_LEGEND_STOPS = [
    (5.0,  "#7D7463"),
    (15.5, "#CBB982"),
    (16.5, "#7AD7F0"),
    (25.0, "#3399CC"),
    (35.0, "#004B80"),
    (36.0, "#FFE600"),
    (43.0, "#FFAA00"),
    (46.5, "#FF5500"),
    (51.0, "#C80000"),
    (55.5, "#4A0008"),
    (57.0, "#F79CF7"),
    (65.0, "#EE55EE"),
    (66.0, "#FFFFFF"),
    (75.0, "#FFFFFF"),
]


def pixel_text_effects(shadow_color="#000000", offset=2.0):
    return [
        pe.Stroke(linewidth=offset * 1.4, foreground=shadow_color, joinstyle="miter"),
        pe.Normal(),
    ]


def build_gis_legend_cmap_and_norm(vmin=5, vmax=75):
    xs = np.arange(vmin, vmax + 1, dtype=np.float64)
    anchor_x = np.array([p[0] for p in GIS_LEGEND_STOPS], dtype=np.float64)
    anchor_rgb = np.array([
        [int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)]
        for _, h in GIS_LEGEND_STOPS
    ], dtype=np.float64) / 255.0

    r = np.interp(xs, anchor_x, anchor_rgb[:, 0])
    g = np.interp(xs, anchor_x, anchor_rgb[:, 1])
    b = np.interp(xs, anchor_x, anchor_rgb[:, 2])

    cmap = ListedColormap(np.column_stack([r, g, b]), name="gis_radar_5_to_75")
    bounds = np.arange(vmin - 0.5, vmax + 1.5, 1.0)
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def tile_to_mercator_bounds(x0, y0, x1_next, y1_next, z):
    proj = ccrs.Mercator()
    n = 2 ** z

    def to_xy(tx, ty):
        lon = tx / n * 360.0 - 180.0
        lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n)))
        lat = math.degrees(lat_rad)
        return proj.transform_point(lon, lat, ccrs.PlateCarree())

    xmin, ymax = to_xy(x0, y0)
    xmax, ymin = to_xy(x1_next, y1_next)
    return xmin, xmax, ymin, ymax


def get_latest_radar_info():
    r = requests.get("https://api.rainviewer.com/public/weather-maps.json", timeout=15)
    r.raise_for_status()
    data = r.json()
    past = data.get("radar", {}).get("past", [])
    if not past:
        raise RuntimeError("找不到 RainViewer 歷史雷達時次")
    latest = past[-1]
    return data["host"] + latest["path"], latest.get("time")


def ts_to_dt(ts):
    if ts is None:
        return datetime.now(DISPLAY_TZ)
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(DISPLAY_TZ)


def format_radar_time(ts):
    dt = ts_to_dt(ts)
    return dt.strftime(f"%Y-%m-%d %H:%M ({TZ_LABEL})")


def render_radar_image(base_url, ts, out_path, zoom=ZOOM, color_id=COLOR_ID, options=OPTIONS):
    time_text = format_radar_time(ts)

    x0, y1 = lonlat_to_tile(LON_MIN, LAT_MIN, zoom)
    x1, y0 = lonlat_to_tile(LON_MAX, LAT_MAX, zoom)

    xs = list(range(min(x0, x1), max(x0, x1) + 1))
    ys = list(range(min(y0, y1), max(y0, y1) + 1))

    tile_size = 256
    canvas = Image.new("RGBA", (len(xs) * tile_size, len(ys) * tile_size), (0, 0, 0, 0))

    for ix, tx in enumerate(xs):
        for iy, ty in enumerate(ys):
            url = f"{base_url}/{tile_size}/{zoom}/{tx}/{ty}/{color_id}/{options}.png"
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                tile_img = Image.open(BytesIO(resp.content)).convert("RGBA")
                canvas.paste(tile_img, (ix * tile_size, iy * tile_size))

    xmin, xmax, ymin, ymax = tile_to_mercator_bounds(xs[0], ys[0], xs[-1] + 1, ys[-1] + 1, zoom)
    rgba_north_up = np.array(canvas)[::-1, :, :]

    cjk_title_fp = make_cjk_font_prop(size=12, weight="bold")
    cjk_leg_fp = make_cjk_font_prop(size=10, weight="bold")
    cjk_src_fp = make_cjk_font_prop(size=9.5, weight="bold")
    pixel_macau_fp = make_pixel_font_prop(size=11, weight="bold")
    pixel_time_fp = make_pixel_font_prop(size=11, weight="bold")
    pixel_tick_fp = make_pixel_font_prop(size=8.5, weight="bold")
    pixel_dbz_fp = make_pixel_font_prop(size=10, weight="bold")

    fig = plt.figure(figsize=(11.0, 8.2), dpi=150, facecolor="#000000")
    gs = GridSpec(
        2, 3,
        figure=fig,
        height_ratios=[6.6, 1.35],
        width_ratios=[1.55, 0.85, 0.65],
        hspace=0.10,
        wspace=0.035,
        left=0.06,
        right=0.97,
        top=0.96,
        bottom=0.06,
    )

    ax_map = fig.add_subplot(gs[0, :], projection=ccrs.PlateCarree())
    ax_map.set_facecolor("#000000")
    ax_map.set_extent(EXTENT, crs=ccrs.PlateCarree())

    ax_map.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#05080F", zorder=0)
    ax_map.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#12161F", zorder=1)
    ax_map.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=1.1, edgecolor="#8FA8C8", zorder=3)
    ax_map.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.9, linestyle="--", edgecolor="#B0C4DE", zorder=3)

    ax_map.imshow(
        rgba_north_up,
        origin="lower",
        extent=[xmin, xmax, ymin, ymax],
        transform=ccrs.Mercator(),
        interpolation="nearest",
        zorder=2,
    )

    gl = ax_map.gridlines(draw_labels=True, linewidth=0.55, color="#4B586E", alpha=0.6, linestyle=":")
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"color": "#D0D7DE", "size": 9, "fontproperties": pixel_tick_fp}
    gl.ylabel_style = {"color": "#D0D7DE", "size": 9, "fontproperties": pixel_tick_fp}

    # 澳門位置：白塊 + 白字 MACAU
    ax_map.scatter(
        [MACAU_LON], [MACAU_LAT],
        s=55,
        marker="s",
        facecolor="#FFFFFF",
        edgecolor="#000000",
        linewidth=1.5,
        transform=ccrs.PlateCarree(),
        zorder=9,
    )
    ax_map.annotate(
        "MACAU",
        xy=(MACAU_LON, MACAU_LAT),
        xytext=(10, 8),
        textcoords="offset points",
        ha="left", va="bottom",
        fontproperties=pixel_macau_fp,
        color="#FFFFFF",
        path_effects=pixel_text_effects("#000000", offset=1.8),
        arrowprops=dict(
            arrowstyle="-",
            color="#FFFFFF",
            lw=1.2,
            shrinkA=0,
            shrinkB=3,
        ),
        transform=ccrs.PlateCarree(),
        zorder=10,
    )

    ax_map.text(
        0.018, 0.965,
        "製作：澳門氣象中心MMC",
        transform=ax_map.transAxes,
        ha="left", va="top",
        fontproperties=cjk_title_fp,
        color="#FFFFFF",
        bbox=dict(boxstyle="square,pad=0.30", facecolor="#121722", edgecolor="#4B586E", linewidth=1.2, alpha=0.90),
        zorder=10,
    )

    ax_leg_box = fig.add_subplot(gs[1, 0])
    ax_leg_box.set_facecolor("#121722")
    ax_leg_box.set_xticks([])
    ax_leg_box.set_yticks([])
    for spine in ax_leg_box.spines.values():
        spine.set_edgecolor("#2D3748")
        spine.set_linewidth(1.0)

    pos_l = ax_leg_box.get_position()
    cax_left = pos_l.x0 + pos_l.width * 0.05
    cax_width = pos_l.width * 0.90
    cax_bottom = pos_l.y0 + pos_l.height * 0.34
    cax_height = pos_l.height * 0.24
    cax = fig.add_axes([cax_left, cax_bottom, cax_width, cax_height])

    cmap, norm = build_gis_legend_cmap_and_norm(5, 75)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    ticks = [5, 15, 25, 35, 45, 55, 65, 75]
    cbar = plt.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks)
    cbar.set_ticklabels([str(t) for t in ticks])
    cbar.ax.tick_params(labelsize=8.5, colors="#E6EDF3", length=3, pad=2)
    for lbl in cbar.ax.get_xticklabels():
        lbl.set_fontproperties(pixel_tick_fp)
        lbl.set_path_effects(pixel_text_effects("#000000", offset=1.2))
    cbar.outline.set_edgecolor("#4B5563")

    fig.text(
        cax_left, cax_bottom + cax_height + 0.012,
        "圖例",
        ha="left", va="bottom",
        fontproperties=cjk_leg_fp,
        color="#E6EDF3",
    )

    t_dbz = fig.text(
        cax_left + cax_width, cax_bottom + cax_height + 0.012,
        "dBZ",
        ha="right", va="bottom",
        fontproperties=pixel_dbz_fp,
        color="#E6EDF3",
    )
    t_dbz.set_path_effects(pixel_text_effects("#000000", offset=1.5))

    ax_time_box = fig.add_subplot(gs[1, 1])
    ax_time_box.set_facecolor("#121722")
    ax_time_box.set_xticks([])
    ax_time_box.set_yticks([])
    for spine in ax_time_box.spines.values():
        spine.set_edgecolor("#2D3748")
        spine.set_linewidth(1.0)

    t_time = ax_time_box.text(
        0.5, 0.5,
        time_text,
        transform=ax_time_box.transAxes,
        ha="center", va="center",
        fontproperties=pixel_time_fp,
        color="#F0F6FC",
    )
    t_time.set_path_effects(pixel_text_effects("#000000", offset=1.6))

    ax_src_box = fig.add_subplot(gs[1, 2])
    ax_src_box.set_facecolor("#121722")
    ax_src_box.set_xticks([])
    ax_src_box.set_yticks([])
    for spine in ax_src_box.spines.values():
        spine.set_edgecolor("#2D3748")
        spine.set_linewidth(1.0)

    ax_src_box.text(
        0.5, 0.5,
        "雷達圖像資料來源：RainViewer",
        transform=ax_src_box.transAxes,
        ha="center", va="center",
        fontproperties=cjk_src_fp,
        color="#E6EDF3",
    )

    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def load_json_list(path, default_records):
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("records"), list):
                return data
        except Exception:
            pass
    return {
        "updated_at": None,
        "latest": None,
        "records": default_records,
    }


def prune_daily_and_2h(day_records, ref_ts):
    cutoff_1d = ref_ts - ONE_DAY_SEC
    cutoff_2h = ref_ts - TWO_HOURS_SEC

    kept_day = []
    for item in day_records:
        ts = item.get("timestamp", 0)
        fname = item.get("file")
        fpath = DAY_DIR / fname if fname else None
        if ts >= cutoff_1d:
            kept_day.append(item)
        else:
            if fpath and fpath.exists():
                try:
                    fpath.unlink()
                except OSError:
                    pass

    kept_names = {x.get("file") for x in kept_day}
    for p in DAY_DIR.glob("*.png"):
        if p.name not in kept_names and p.stat().st_mtime < cutoff_1d:
            try:
                p.unlink()
            except OSError:
                pass

    records_2h = [item for item in kept_day if item.get("timestamp", 0) >= cutoff_2h]
    return kept_day, records_2h


def update_radar_pipeline():
    DAY_DIR.mkdir(parents=True, exist_ok=True)
    base_url, ts = get_latest_radar_info()
    if ts is None:
        ts = int(datetime.now(timezone.utc).timestamp())

    day_doc = load_json_list(DAY_DOC_FILE, [])
    day_records = day_doc.get("records", [])

    already_exists = any(r.get("timestamp") == ts for r in day_records)
    if not already_exists:
        dt_local = ts_to_dt(ts)
        fname = f"radar_{dt_local.strftime('%Y%m%d_%H%M')}.png"
        fpath = DAY_DIR / fname
        render_radar_image(base_url, ts, str(fpath))
        Image.open(fpath).save(LATEST_FILE)

        day_records.append({
            "timestamp": ts,
            "time_label": format_radar_time(ts),
            "file": fname,
            "url": f"radar_data/day/{fname}",
        })
        day_records.sort(key=lambda x: x["timestamp"])

    kept_day, records_2h = prune_daily_and_2h(day_records, ts)
    now_str = datetime.now(DISPLAY_TZ).strftime(f"%Y-%m-%d %H:%M ({TZ_LABEL})")

    latest_day = kept_day[-1] if kept_day else None
    latest_2h = records_2h[-1] if records_2h else None

    DAY_DOC_FILE.write_text(json.dumps({
        "retention_hours": 24,
        "cleanup_interval_days": 1,
        "update_interval_minutes": 10,
        "updated_at": now_str,
        "latest": latest_day,
        "records": kept_day,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    DOC_2H_FILE.write_text(json.dumps({
        "retention_hours": 2,
        "update_interval_minutes": 10,
        "updated_at": now_str,
        "latest": latest_2h,
        "records": records_2h,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Done. Day records (<=24h): {len(kept_day)}, 2h doc records (<=2h): {len(records_2h)}")


if __name__ == "__main__":
    update_radar_pipeline()
