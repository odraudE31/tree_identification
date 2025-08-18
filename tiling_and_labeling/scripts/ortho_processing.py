import rasterio
import geopandas as gpd
from shapely.geometry import box
import os

# === INPUTS ===
# Directory containing your GeoTIFF raster files
tif_dir = "/home/eduardo/Downloads/Klabin/Orthophotos"

# List all .tif files in the directory
tif_files = [os.path.join(tif_dir, f) for f in os.listdir(tif_dir) if f.lower().endswith('.tif')]
# Path to the GeoJSON file with GPS points of exotic trees
points_path = "/home/eduardo/Downloads/Klabin/Pontos_Exotica/Pontos_Exotica.shp"
# Output directories for image tiles and label files
out_img_dir = "/home/eduardo/Downloads/Klabin/dataset/images"
out_lbl_dir = "/home/eduardo/Downloads/Klabin/dataset/labels"

# Size of each tile in pixels
tile_size = 512  # pixels
# Buffer radius in meters for each point
buffer_m = 5     # buffer radius in meters

# Create output directories if they don't exist
os.makedirs(out_img_dir, exist_ok=True)
os.makedirs(out_lbl_dir, exist_ok=True)


# === FUNCTION TO CROP AND SAVE TILE ===
def save_tile(x_off, y_off, idx, raster, gdf, out_img_dir, out_lbl_dir):
    # Define a window for the tile
    window = rasterio.windows.Window(x_off, y_off, tile_size, tile_size)
    transform_tile = raster.window_transform(window)

    out_img = f"{out_img_dir}/tile_{idx}.png"
    out_lbl = f"{out_lbl_dir}/tile_{idx}.txt"

    # Save the image tile as PNG
    with rasterio.open(
        out_img, "w",
        driver="PNG",
        height=tile_size,
        width=tile_size,
        count=raster.count,
        dtype=raster.dtypes[0],
        crs=raster.crs,
        transform=transform_tile
    ) as dst:
        dst.write(raster.read(window=window))

    # Create YOLO bounding boxes for objects in this tile
    window_geom = box(*raster.window_bounds(window))
    inter = gdf[gdf.intersects(window_geom)]

    labels = []
    for geom in inter.geometry:
        # Get the intersection bounding box (xmin, ymin, xmax, ymax)
        bbox = geom.intersection(window_geom).bounds
        xmin, ymin, xmax, ymax = bbox

        # Convert coordinates to pixel values relative to the tile
        col_min, row_min = ~transform_tile * (xmin, ymax)
        col_max, row_max = ~transform_tile * (xmax, ymin)

        # Normalize to YOLO format (center_x, center_y, width, height, all relative to tile size)
        x_center = (col_min + col_max) / (2 * tile_size)
        y_center = (row_min + row_max) / (2 * tile_size)
        w = (col_max - col_min) / tile_size
        h = (row_max - row_min) / tile_size

        labels.append(f"0 {x_center} {y_center} {w} {h}")

    # Save label file in YOLO format
    with open(out_lbl, "w") as f:
        f.write("\n".join(labels))

# === PROCESS EACH TIF FILE ONE BY ONE ===
for tif_path in tif_files:
    print(f"Processing {tif_path}...")
    raster = rasterio.open(tif_path)
    transform = raster.transform

    # Read the shapefile and reproject to raster CRS
    gdf = gpd.read_file(points_path)
    gdf = gdf.to_crs(raster.crs)
    gdf["geometry"] = gdf.buffer(buffer_m)

    # Create output subfolders for each raster (optional, for organization)
    base_name = os.path.splitext(os.path.basename(tif_path))[0]
    img_dir = os.path.join(out_img_dir, base_name)
    lbl_dir = os.path.join(out_lbl_dir, base_name)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    idx = 0
    for y in range(0, raster.height, tile_size):
        for x in range(0, raster.width, tile_size):
            # Check if the tile is fully inside the raster
            if x + tile_size > raster.width or y + tile_size > raster.height:
                continue  # skip tiles that go beyond the image border
            save_tile(x, y, idx, raster, gdf, img_dir, lbl_dir)
            idx += 1
    print(f"✅ Tiles and labels generated for {tif_path}!")
