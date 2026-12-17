"""Download IGN public references and prepare an aligned, real three-task patch."""

import argparse
import hashlib
import json
import os
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import requests


IGN = "https://data.geopf.fr/telechargement/download/OCSGE"
AEF = os.environ.get(
    "BENCHMARK_AEF_BASE", "https://storage.googleapis.com/alphaearth_foundations/satellite_embedding/v1/annual",
)
AEF_INDEX = os.environ.get(
    "BENCHMARK_AEF_INDEX",
    "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/aef_index.parquet",
)
STAC = "https://earth-search.aws.element84.com/v1/search"
DEPARTMENTS = ("D034", "D011")
YEARS = (2018, 2021)
CRS = "EPSG:2154"
SIZE = 128
BANDS = ("blue", "green", "red", "rededge1", "rededge2", "rededge3",
         "nir", "nir08", "swir16", "swir22")
CLASSES = ("anthropogenic", "bare_or_snow", "water", "woody", "non_woody")
CENTRES = {"D034": (3.855, 43.595), "D011": (2.35, 43.205)}


def download(url, path):
    """Cache complete downloads; resume only when the server honours Range."""
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    size = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={size}-"} if size else {}
    print(f"Downloading {path.name}", file=sys.stderr, flush=True)
    with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        append = response.status_code == 206 and size > 0
        if append and not response.headers.get("Content-Range", "").startswith(f"bytes {size}-"):
            raise RuntimeError(f"Unexpected byte range for {url}")
        with partial.open("ab" if append else "wb") as output:
            for data in response.iter_content(chunk_size=1024 * 1024):
                output.write(data)
    os.replace(partial, path)
    return path


def ign_archive(department, year):
    stem = f"OCS-GE_2-0__GPKG_LAMB93_{department}_{year}-01-01"
    return f"{IGN}/{stem}/{stem}.7z", f"{stem}.7z"


def ign_vector(department, year, cache):
    import py7zr

    url, name = ign_archive(department, year)
    gpkg = cache / f"ocs_{department}_{year}.gpkg"
    if gpkg.is_file():
        return gpkg
    archive = download(url, cache / name)
    staging = cache / f"{department}_{year}_extracted"
    with py7zr.SevenZipFile(archive) as reader:
        members = [n for n in reader.getnames() if n.lower().endswith(".gpkg")]
        occupation = [n for n in members if "occupation_sol" in Path(n).stem.lower()]
        targets = occupation or members
        if len(targets) != 1:
            raise RuntimeError(f"Cannot identify OCCUPATION_SOL GeoPackage: {members}")
        member = Path(targets[0])
        if member.is_absolute() or ".." in member.parts:
            raise RuntimeError(f"Unexpected archive member: {member}")
        reader.extract(path=staging, targets=targets)
    os.replace(staging / member, gpkg)
    return gpkg


def cover_class(code):
    if code.startswith("CS1.1"):
        return 1
    if code == "CS1.2.2":
        return 3
    if code.startswith("CS1.2"):
        return 2
    if code.startswith("CS2.1"):
        return 4
    if code.startswith("CS2.2"):
        return 5
    raise ValueError(f"Unrecognized OCS GE cover code: {code!r}")


def raster_labels(path, bounds, grid):
    import pyogrio
    import shapely
    from pyogrio.raw import read
    from rasterio.features import rasterize

    layers = [name for name, _ in pyogrio.list_layers(path)]
    layer = next((n for n in layers if n.lower() == "occupation_sol"), None)
    if layer is None:
        raise ValueError(f"OCCUPATION_SOL layer missing in {path}: {layers}")
    info = pyogrio.read_info(path, layer=layer)
    if info["crs"] != CRS:
        raise ValueError(f"Expected {CRS} labels, found {info['crs']}")
    field_names = {n.lower(): n for n in info["fields"]}
    columns = [field_names["code_cs"], field_names["code_us"]]
    metadata, _, geometry, fields = read(path, layer=layer, bbox=bounds, columns=columns)
    data = {key.lower(): col for key, col in zip(metadata["fields"], fields)}
    cover, road, built = [], [], []
    for geom, cs, us in zip(shapely.from_wkb(geometry), data["code_cs"], data["code_us"]):
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        cover.append((geom, cover_class(cs)))
        if us == "US4.1.1":
            road.append((geom, 1))
        if cs == "CS1.1.1.1":
            built.append(geom)
    shape = (grid["height"], grid["width"])
    affine = grid["transform"]
    if not cover:
        raise ValueError("No occupation polygons intersect the requested patch.")
    landcover = rasterize(cover, out_shape=shape, transform=affine, dtype="uint8")
    roads = rasterize(road, out_shape=shape, transform=affine, dtype="uint8") if road else np.zeros(shape, np.uint8)
    building = np.zeros(shape, np.float32)
    if built:
        # Exact fractional coverage on candidate pixels only. Union avoids double counting.
        footprint = shapely.union_all(built)
        touched = rasterize([(footprint, 1)], out_shape=shape, transform=affine, all_touched=True)
        # Clip once per window so each pixel intersects only the local part of the union.
        for row in range(0, shape[0], 64):
            for col in range(0, shape[1], 64):
                end_row, end_col = min(row + 64, shape[0]), min(col + 64, shape[1])
                local_rows, local_cols = np.where(touched[row:end_row, col:end_col])
                if not len(local_rows):
                    continue
                west, north = affine * (col, row)
                east, south = affine * (end_col, end_row)
                local = shapely.intersection(footprint, shapely.box(west, south, east, north))
                rows, cols = local_rows + row, local_cols + col
                left = affine.c + cols * 10
                top = affine.f - rows * 10
                pixels = shapely.box(left, top - 10, left + 10, top)
                building[rows, cols] = np.clip(shapely.area(shapely.intersection(pixels, local)) / 100, 0, 1)
    return roads, building, landcover


def read_cog(url, grid, *, nodata=None, bilinear=False):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    options = {**grid, "dtype": "float32", "nodata": np.nan}
    if nodata is not None:
        options["src_nodata"] = nodata
    options["resampling"] = Resampling.bilinear if bilinear else Resampling.nearest
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_CONNECTTIMEOUT="20",
                      GDAL_HTTP_TIMEOUT="150", GDAL_HTTP_MAX_RETRY="2"):
        with rasterio.open(url) as src, WarpedVRT(src, **options) as vrt:
            return vrt.read(masked=True).filled(np.nan)


def read_alpha_window(url, grid):
    import rasterio
    from rasterio.transform import array_bounds
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window

    height, width = grid["height"], grid["width"]
    bounds = array_bounds(height, width, grid["transform"])
    result = np.full((64, height, width), np.nan, np.float32)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="40",
                      GDAL_HTTP_MAX_RETRY="1", GDAL_HTTP_VERSION="1.1", CPL_VSIL_CURL_CHUNK_SIZE="65536"):
        with rasterio.open(url) as src:
            if src.count != 64:
                raise ValueError(f"Expected 64 AlphaEarth bands in {url}")
            west, south, east, north = transform_bounds(grid["crs"], src.crs, *bounds)
            inverse = ~src.transform
            cols, rows = zip(*(inverse * (x, y) for x in (west, east) for y in (south, north)))
            # The exported TIFF can have a positive row scale.
            left = max(0, int(np.floor(min(cols))) - 2)
            top = max(0, int(np.floor(min(rows))) - 2)
            right = min(src.width, int(np.ceil(max(cols))) + 2)
            bottom = min(src.height, int(np.ceil(max(rows))) + 2)
            if right <= left or bottom <= top:
                return result
            window = Window(left, top, right - left, bottom - top)
            raw = src.read(window=window).astype(np.float32)
            raw[raw == -128] = np.nan
            reproject(
                raw, result, src_crs=src.crs, src_transform=src.window_transform(window),
                src_nodata=np.nan, dst_crs=grid["crs"], dst_transform=grid["transform"],
                dst_nodata=np.nan,
            )
    return result


def alphaearth(index, bbox, year, grid):
    import duckdb

    west, south, east, north = bbox
    with duckdb.connect() as db:
        rows = db.execute(
            """SELECT path, utm_zone FROM read_parquet(?)
               WHERE year = ? AND wgs84_west < ? AND wgs84_south < ?
               AND wgs84_east > ? AND wgs84_north > ?
               ORDER BY utm_zone, utm_west, utm_south""",
            [str(index), year, east, north, west, south],
        ).fetchall()
    result = np.full((64, grid["height"], grid["width"]), np.nan, np.float32)
    urls = []
    for source, zone in rows:
        url = f"{AEF}/{year}/{zone}/{source.rsplit('/', 1)[-1]}"
        raw = read_alpha_window(url, grid)
        valid = np.isfinite(raw).all(axis=0) & ~np.isfinite(result).all(axis=0)
        result[:, valid] = np.sign(raw[:, valid]) * (raw[:, valid] / 127.5) ** 2
        urls.append(url)
    if not urls:
        raise RuntimeError("No AlphaEarth COG intersects this patch and year.")
    return result, urls


def tessera(bbox, year, grid):
    from geotessera import GeoTesseraZarr
    from rasterio.warp import reproject

    client = GeoTesseraZarr()
    values, transform, crs = client.read_region(bbox, year=year)
    if values.ndim != 3 or 128 not in (values.shape[0], values.shape[-1]):
        raise ValueError(f"Unexpected TESSERA array shape: {values.shape}")
    if values.shape[-1] == 128:
        values = np.moveaxis(values, -1, 0)
    result = np.full((128, grid["height"], grid["width"]), np.nan, np.float32)
    reproject(
        values, result, src_crs=crs, src_transform=transform,
        src_nodata=np.nan, dst_crs=grid["crs"], dst_transform=grid["transform"],
        dst_nodata=np.nan,
    )
    return result


def quarterly_scenes(bbox, start, end):
    from shapely.geometry import box, shape

    params = {"collections": "sentinel-2-l2a", "bbox": ",".join(map(str, bbox)),
              "datetime": f"{start}T00:00:00Z/{end}T00:00:00Z", "limit": 100}
    result = requests.get(STAC, params=params, timeout=(20, 120))
    result.raise_for_status()
    footprint = box(*bbox)
    days = {}
    while True:
        body = result.json()
        for item in body["features"]:
            properties = item["properties"]
            when = properties["datetime"][:10]
            if not str(start) <= when < str(end):
                continue
            # 2018/2021 native pre-PB04 acquisitions avoid mixed BOA-offset conventions.
            if float(properties.get("s2:processing_baseline") or 99) >= 4:
                continue
            if not shape(item["geometry"]).covers(footprint):
                continue
            if not all(key in item["assets"] for key in (*BANDS, "scl")):
                continue
            current = days.get(when)
            key = (properties.get("eo:cloud_cover", 100), item["id"])
            if current is None or key < current[0]:
                days[when] = (key, item)
        next_page = next((link for link in body.get("links", []) if link["rel"] == "next"), None)
        if not next_page:
            break
        result = requests.get(next_page["href"], timeout=(20, 120))
        result.raise_for_status()
    return [item for _, item in sorted(days.values(), key=lambda x: x[0])]


def scene_bands(item, grid):
    assets = item["assets"]
    scl = read_cog(assets["scl"]["href"], grid)[0]
    clear = np.isin(scl, (4, 5, 6))
    if not clear.any():
        return None
    bands = []
    for key in BANDS:
        asset = assets[key]
        band = asset.get("raster:bands", [{}])[0]
        if band.get("offset", 0) != 0:
            raise ValueError(f"Unexpected reflectance offset for native scene {item['id']}")
        native_10m = key in ("blue", "green", "red", "nir")
        image = read_cog(asset["href"], grid, nodata=0, bilinear=not native_10m)[0]
        bands.append(np.where(clear, image * band.get("scale", 0.0001), np.nan))
    for a, b in ((6, 2), (1, 6), (8, 6)):  # NDVI, NDWI, NDBI
        denominator = bands[a] + bands[b]
        index = np.full_like(denominator, np.nan)
        np.divide(bands[a] - bands[b], denominator, out=index, where=np.isfinite(denominator) & (denominator != 0))
        bands.append(index)
    return np.stack(bands)


def sentinel2(bbox, year, grid, scene_limit):
    quarters, used = [], []
    for start_month in (1, 4, 7, 10):
        start = date(year, start_month, 1)
        end = date(year, start_month + 3, 1) if start_month < 10 else date(year + 1, 1, 1)
        images, ids = [], []
        for item in quarterly_scenes(bbox, start, end):
            values = scene_bands(item, grid)
            if values is not None:
                images.append(values)
                ids.append(item["id"])
            if scene_limit and len(images) >= scene_limit:
                break
        if images:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                median = np.nanmedian(np.stack(images), axis=0)
        else:
            median = np.full((13, grid["height"], grid["width"]), np.nan, np.float32)
        valid = np.isfinite(median).all(axis=0, keepdims=True).astype(np.float32)
        quarters.append(np.concatenate([median, valid]))
        used.append(ids)
        print(f"{start}: {len(ids)} contributing Sentinel-2 acquisitions", flush=True)
    return np.concatenate(quarters), used


def save_patch(args):
    from rasterio.transform import from_origin
    from rasterio.warp import transform, transform_bounds

    lon, lat = args.centre or CENTRES[args.department]
    if args.block:
        west, bottom = (value * 10000 for value in args.block)
        north = bottom + 10000
    elif args.origin:
        west, north = args.origin
    else:
        xs, ys = transform("EPSG:4326", CRS, [lon], [lat])
        west, north = round((xs[0] - 640) / 10) * 10, round((ys[0] + 640) / 10) * 10
    affine = from_origin(west, north, 10, 10)
    size = 1000 if args.block else SIZE
    bounds = (west, north - size * 10, west + size * 10, north)
    bbox = transform_bounds(CRS, "EPSG:4326", *bounds, densify_pts=21)
    grid = {"crs": CRS, "transform": affine, "width": size, "height": size}
    offsets = range(52, 52 + 7 * SIZE, SIZE) if args.block else (0,)
    if args.block and not args.labels_only:
        names = (f"{args.department}_{args.year}_{west + 10 * col}_{north - 10 * row}.json"
                 for row in offsets for col in offsets)
        if all((args.output / name).is_file() for name in names):
            print(f"{args.department} {args.year} {args.block}: already processed", flush=True)
            return
    vector = args.vector or ign_vector(args.department, args.year, args.cache)
    road, building, landcover = raster_labels(vector, bounds, grid)
    valid = landcover > 0
    features = {}
    report = {
        "department": args.department, "year": args.year, "reference": ign_archive(args.department, args.year)[0],
        "vector_override": str(args.vector) if args.vector else None,
        "crs": CRS, "transform": list(affine)[:6], "bounds": list(bounds), "bbox": list(bbox),
        "label_coverage": float(valid.mean()), "classes": CLASSES, "pilot": bool(args.scene_limit),
    }
    if not args.labels_only:
        index = download(AEF_INDEX, args.cache / "aef_index.parquet")
        a, urls = alphaearth(index, bbox, args.year, grid)
        t = tessera(bbox, args.year, grid)
        b, scenes = sentinel2(bbox, args.year, grid, args.scene_limit)
        a_valid, t_valid = (np.isfinite(data).all(axis=0) for data in (a, t))
        valid &= a_valid & t_valid
        features = {"B": b, "A": a, "T": t}
        report.update(
            alphaearth_sources=urls, tessera_release="v1.1-dclimate", sentinel2_items=scenes,
            alphaearth_coverage=float(a_valid.mean()), tessera_coverage=float(t_valid.mean()),
        )
    args.output.mkdir(parents=True, exist_ok=True)
    completed = 0
    for row in offsets:
        for col in offsets:
            window = np.s_[row:row + SIZE, col:col + SIZE]
            w, n = west + 10 * col, north - 10 * row
            patch = write_patch(args, report, w, n, valid[window], road[window], building[window],
                                landcover[window], {key: data[:, window[0], window[1]] for key, data in features.items()})
            completed += int(patch)
    print(f"{completed} eligible patches written to {args.output}", flush=True)
    if not args.block and features and not completed:
        raise SystemExit("Patch failed the predeclared common-coverage criteria; inspect its JSON.")


def write_patch(args, source, west, north, valid, road, building, landcover, features):
    fractions = np.array([(valid & (landcover == k)).sum() / max(1, valid.sum()) for k in range(1, len(CLASSES) + 1)])
    report = dict(source, west=west, north=north, common_coverage=float(valid.mean()),
                  road_pixels=int((road & valid).sum()), built_pixels=int(((building > 0) & valid).sum()),
                  landcover_fractions=fractions.tolist())
    report["patch_transform"] = [10, 0, west, 0, -10, north]
    report["patch_bounds"] = [west, north - 1280, west + 1280, north]
    if features:
        quarter = ((features["B"][13::14] == 1) & valid).sum(axis=(1, 2)) / max(1, valid.sum())
        report.update(quarter_coverage=quarter.tolist(),
                      eligible=bool(valid.mean() >= 0.9 and (quarter >= 0.9).sum() >= 2))
    tag = f"{args.department}_{args.year}_{west}_{north}"
    path = args.output / f"{tag}.npz"
    if report.get("eligible"):
        partial = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            partial, **features, valid=valid, road=road.astype(bool) & valid,
            building=np.where(valid, building, np.nan),
            landcover_codes=np.arange(1, len(CLASSES) + 1), landcover_fractions=fractions,
        )
        os.replace(partial, path)
        with path.open("rb") as fp:
            report["patch_sha256"] = hashlib.file_digest(fp, "sha256").hexdigest()
        report["patch_file"] = path.name
    report_path = args.output / f"{tag}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if not args.block:
        print(report_path, flush=True)
    return bool(report.get("eligible"))


def list_blocks(vector, department):
    from math import floor

    from pyogrio import list_layers, read_info
    from pyogrio.raw import read

    layer = next(name for name, _ in list_layers(vector) if name.lower() == "occupation_sol")
    west, south, east, north = read_info(vector, layer=layer, force_total_bounds=True)["total_bounds"]
    for x in range(floor(west / 10000), floor(east / 10000) + 1):
        for y in range(floor(south / 10000), floor(north / 10000) + 1):
            bounds = (x * 10000, y * 10000, (x + 1) * 10000, (y + 1) * 10000)
            _, _, geometry, _ = read(vector, layer=layer, bbox=bounds, max_features=1, columns=[])
            if len(geometry):
                print(f"{department}\t{x}\t{y}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--department", choices=DEPARTMENTS, default="D034")
    parser.add_argument("--year", type=int, choices=YEARS, default=2021)
    parser.add_argument("--centre", type=float, nargs=2, metavar=("LON", "LAT"))
    parser.add_argument("--origin", type=int, nargs=2, metavar=("WEST", "NORTH"),
                        help="Exact Lambert-93 10 m patch origin, overriding --centre")
    parser.add_argument("--block", type=int, nargs=2, metavar=("X", "Y"),
                        help="Prepare a 10 km Lambert-93 block as 49 non-overlapping candidate patches")
    parser.add_argument("--list-blocks", action="store_true", help="List blocks that intersect the selected IGN reference")
    parser.add_argument("--cache", type=Path, default=Path("data_cache"))
    parser.add_argument("--output", type=Path, default=Path("pilot_outputs"))
    parser.add_argument("--vector", type=Path, help="Use an already extracted IGN GeoPackage")
    parser.add_argument("--labels-only", action="store_true")
    parser.add_argument("--download-labels", action="store_true", help="Fetch all four pinned IGN archives without extracting")
    parser.add_argument("--scene-limit", type=int, default=2,
                        help="Usable scenes per quarter for pilot only; 0 uses all eligible scenes")
    args = parser.parse_args()
    if args.scene_limit < 0 or (args.origin and any(value % 10 for value in args.origin)):
        parser.error("Use a nonnegative scene limit and a 10 m-aligned origin.")
    if args.download_labels:
        for department in DEPARTMENTS:
            for year in YEARS:
                url, name = ign_archive(department, year)
                download(url, args.cache / name)
        return
    if args.list_blocks:
        list_blocks(args.vector or ign_vector(args.department, args.year, args.cache), args.department)
        return
    if args.block and args.scene_limit:
        parser.error("Use --scene-limit 0 when preparing benchmark blocks.")
    save_patch(args)


if __name__ == "__main__":
    main()
