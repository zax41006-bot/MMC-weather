from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path
import bz2
import boto3
from botocore import UNSIGNED
from botocore.config import Config
import matplotlib

matplotlib.use("Agg")

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from pyresample.geometry import AreaDefinition
from satpy import Scene

# ================= 設定區 =================
SOUTH_CHINA_BBOX = (105.0, 15.0, 122.0, 28.0)
RES_DEG = 0.02
MACAU_LON, MACAU_LAT = 113.55, 22.17

# 同時產出單波段與真實色兩個要素
ENABLE_SINGLE_BAND = True
ENABLE_TRUE_COLOR = True

SINGLE_BAND = "B13"
TRUE_COLOR_BANDS = ["B01", "B02", "B03"]
GAMMA = 2.2

MINUTES_DELAY = 30
RETENTION_HOURS = 6
CLEANUP_OLD_HSD = True
CLEANUP_OLD_IMAGES = True
MAX_WORKERS = 8

OUTPUT_DIR_NAME = "himawari9_sc"

COASTLINE_COLOR = "#FFD400"
BORDER_COLOR = "#FFD400"
LINE_WIDTH = 0.9


def get_candidate_utc_slots(minutes_delay: int = 30, lookback_slots: int = 6) -> list[datetime]:
    now_utc = datetime.now(timezone.utc) - timedelta(minutes=minutes_delay)
    floored_min = (now_utc.minute // 10) * 10
    base_dt = now_utc.replace(minute=floored_min, second=0, microsecond=0)
    return [base_dt - timedelta(minutes=10 * i) for i in range(lookback_slots)]


def download_himawari9_hsd_multi(
    dt_utc: datetime, bands: list[str], out_dir: Path, max_workers: int = 8
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))
    bucket = "noaa-himawari9"
    hhmm = dt_utc.strftime("%H%M")

    tasks = []
    for band in bands:
        prefix = f"AHI-L1b-FLDK/{dt_utc:%Y/%m/%d}/{hhmm}/HS_H09_{dt_utc:%Y%m%d}_{hhmm}_{band}_"
        resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
        contents = resp.get("Contents", [])
        if not contents:
            return []

        for obj in contents:
            key = obj["Key"]
            fname = Path(key).name
            local_compressed = out_dir / fname
            dat_path = out_dir / (fname[:-4] if fname.endswith(".bz2") else fname)
            tasks.append((key, fname, local_compressed, dat_path))

    def _fetch_one(item):
        key, fname, local_compressed, dat_path = item
        if not dat_path.exists():
            if not local_compressed.exists():
                s3.download_file(bucket, key, str(local_compressed))

            if fname.endswith(".bz2"):
                with bz2.open(local_compressed, "rb") as f_in, open(dat_path, "wb") as f_out:
                    f_out.write(f_in.read())
                local_compressed.unlink(missing_ok=True)

        return str(dat_path)

    results: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, t) for t in tasks]
        for fut in as_completed(futures):
            results.append(fut.result())

    return sorted(results)


def cleanup_expired_hsd_files(hsd_dir: Path, retention_hours: int = 6) -> None:
    if not hsd_dir.exists():
        return
    cutoff_ts = (datetime.now(timezone.utc) - timedelta(hours=retention_hours)).timestamp()
    for p in hsd_dir.iterdir():
        if p.is_file() and p.stat().st_mtime < cutoff_ts:
            p.unlink(missing_ok=True)


def cleanup_old_images(img_dir: Path, retention_hours: int = 6) -> None:
    if not img_dir.exists():
        return
    cutoff_ts = (datetime.now(timezone.utc) - timedelta(hours=retention_hours)).timestamp()
    for p in img_dir.glob("himawari9_sc_*.png"):
        if p.is_file() and p.stat().st_mtime < cutoff_ts:
            p.unlink(missing_ok=True)


def build_south_china_area(bbox: tuple[float, float, float, float], res_deg: float = 0.02) -> AreaDefinition:
    lon_min, lat_min, lon_max, lat_max = bbox
    width = int(round((lon_max - lon_min) / res_deg))
    height = int(round((lat_max - lat_min) / res_deg))
    return AreaDefinition(
        area_id="south_china",
        description="South China Lat/Lon Grid",
        proj_id="south_china_ll",
        projection={"proj": "longlat", "datum": "WGS84"},
        width=width,
        height=height,
        area_extent=(lon_min, lat_min, lon_max, lat_max),
    )


def add_10m_land_boundaries(
    ax, lon_min: float, lon_max: float, lat_min: float, lat_max: float, grid_color: str = "white"
) -> None:
    coast_10m = cfeature.NaturalEarthFeature(
        category="physical",
        name="coastline",
        scale="10m",
        facecolor="none",
        edgecolor=COASTLINE_COLOR,
        linewidth=LINE_WIDTH,
        zorder=4,
    )
    borders_10m = cfeature.NaturalEarthFeature(
        category="cultural",
        name="admin_0_boundary_lines_land",
        scale="10m",
        facecolor="none",
        edgecolor=BORDER_COLOR,
        linewidth=LINE_WIDTH * 0.85,
        linestyle="-",
        zorder=4,
    )

    ax.add_feature(coast_10m)
    ax.add_feature(borders_10m)
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.5,
        color=grid_color,
        alpha=0.35,
        linestyle="--",
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 9}
    gl.ylabel_style = {"size": 9}


def _normalize_reflectance(da) -> np.ndarray:
    vals = np.asarray(da.values, dtype=np.float32)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    units = da.attrs.get("units", "")
    if "%" in units or np.nanmax(vals) > 1.5:
        vals = vals / 100.0
    return np.clip(vals, 0.0, 1.0)


def make_true_color_rgb(r_da, g_da, b_da, gamma: float = 2.2) -> np.ndarray:
    r = np.power(_normalize_reflectance(r_da), 1.0 / gamma)
    g = np.power(_normalize_reflectance(g_da), 1.0 / gamma)
    b = np.power(_normalize_reflectance(b_da), 1.0 / gamma)
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def save_map_figure(
    scn_sc,
    product_tag: str,
    dt_mst: datetime,
    output_dir: Path,
    is_true_color: bool = False,
) -> Path:
    lon_min, lat_min, lon_max, lat_max = SOUTH_CHINA_BBOX
    data_crs = ccrs.PlateCarree()

    fig = plt.figure(figsize=(8.5, 7.5))
    ax = plt.axes(projection=data_crs)

    if is_true_color:
        arr_plot = make_true_color_rgb(scn_sc["B03"], scn_sc["B02"], scn_sc["B01"], gamma=GAMMA)
        ax.imshow(
            arr_plot,
            extent=(lon_min, lon_max, lat_min, lat_max),
            origin="upper",
            transform=data_crs,
            zorder=1,
        )
        grid_color = "black"
    else:
        data_da = scn_sc[product_tag]
        arr = data_da.values
        if data_da.attrs.get("units") == "K":
            ax.imshow(
                arr,
                extent=(lon_min, lon_max, lat_min, lat_max),
                origin="upper",
                transform=data_crs,
                cmap="gray_r",
                vmin=190.0,
                vmax=310.0,
                zorder=1,
            )
        else:
            arr_plot = np.moveaxis(arr, 0, -1) if arr.ndim == 3 else arr
            arr_plot = np.clip(arr_plot, 0.0, 1.0)
            ax.imshow(
                arr_plot,
                extent=(lon_min, lon_max, lat_min, lat_max),
                origin="upper",
                transform=data_crs,
                cmap=None if arr_plot.ndim == 3 else "gray",
                zorder=1,
            )
        grid_color = "white"

    add_10m_land_boundaries(ax, lon_min, lon_max, lat_min, lat_max, grid_color=grid_color)

    ax.scatter(
        MACAU_LON,
        MACAU_LAT,
        transform=data_crs,
        c="red",
        s=38,
        edgecolors="white",
        linewidths=1.0,
        label="Macau",
        zorder=6,
    )
    ax.legend(loc="upper left", framealpha=0.85)

    yyyy_mm_dd = dt_mst.strftime("%Y-%m-%d")
    yyyymmdd = dt_mst.strftime("%Y%m%d")
    hhmm_mst = dt_mst.strftime("%H%M")
    hh_colon_mm_mst = dt_mst.strftime("%H:%M")

    ax.set_title(f"Himawari-9 Weather Satellite Imagery | {yyyy_mm_dd} {hh_colon_mm_mst} MST | [MMC]")
    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"himawari9_sc_{product_tag}_{yyyymmdd}_{hhmm_mst}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_auto_south_china_cloud_map() -> None:
    base_dir = Path(".")
    hsd_dir = base_dir / "hsd_data"
    output_dir = base_dir / OUTPUT_DIR_NAME

    if CLEANUP_OLD_HSD:
        cleanup_expired_hsd_files(hsd_dir, retention_hours=RETENTION_HOURS)

    needed_bands: list[str] = []
    if ENABLE_SINGLE_BAND and SINGLE_BAND not in needed_bands:
        needed_bands.append(SINGLE_BAND)
    if ENABLE_TRUE_COLOR:
        for b in TRUE_COLOR_BANDS:
            if b not in needed_bands:
                needed_bands.append(b)

    if not needed_bands:
        print("[提醒] 未啟用任何波段或影像要素。")
        return

    files: list[str] = []
    used_dt: datetime | None = None

    for dt_slot in get_candidate_utc_slots(minutes_delay=MINUTES_DELAY, lookback_slots=6):
        print(f"[查詢] 嘗試抓取 {dt_slot:%Y-%m-%d %H:%M} UTC 的 {needed_bands} ...")
        files = download_himawari9_hsd_multi(dt_slot, needed_bands, hsd_dir, max_workers=MAX_WORKERS)
        if files:
            used_dt = dt_slot
            break

    if not files or used_dt is None:
        print("[提醒] 近期多個時次皆未抓到完整檔案，請檢查網路連線或稍後再試。")
        return

    print(f"[載入] 共取得 {len(files)} 個分塊檔案，開始重投影並裁切華南區域...")
    scn = Scene(reader="ahi_hsd", filenames=files)
    scn.load(needed_bands)

    target_area = build_south_china_area(SOUTH_CHINA_BBOX, res_deg=RES_DEG)
    scn_sc = scn.resample(target_area, resampler="nearest")
    dt_mst = used_dt + timedelta(hours=8)

    if ENABLE_SINGLE_BAND:
        p1 = save_map_figure(scn_sc, SINGLE_BAND, dt_mst, output_dir, is_true_color=False)
        print(f"[完成] 已更新單波段（{SINGLE_BAND}）：{p1}")

    if ENABLE_TRUE_COLOR:
        p2 = save_map_figure(scn_sc, "TRUE_COLOR", dt_mst, output_dir, is_true_color=True)
        print(f"[完成] 已更新真實色（TRUE_COLOR）：{p2}")

    if CLEANUP_OLD_IMAGES:
        cleanup_old_images(output_dir, retention_hours=RETENTION_HOURS)


if __name__ == "__main__":
    run_auto_south_china_cloud_map()
