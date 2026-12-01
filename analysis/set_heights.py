"""Height of every building: the drone height if available, else the surveyed number of stories x 3 m, else
the GlobalBuildingAtlas height already in the file. Rewrites data_private/ and the surveyed buildings of data/.

Like footprint_features.py it needs the unaltered footprint-attribute files of the authors (SURVEY_ATTRIBUTES_DIR), so it is
not part of reproduce_paper.py. Run it before the splits are made when the heights change."""
import os
import geopandas as gpd, numpy as np, pandas as pd
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
# Folder with the authors' unaltered footprint-attribute files (not public): set SURVEY_ATTRIBUTES_DIR.
SOURCES = Path(os.environ.get("SURVEY_ATTRIBUTES_DIR", REPO / "data_private" / "attributes"))
FLOOR = 3.0; MIN_H = 2.5
SRC = {"guatemala/zona1": "Guatemala/Zona1/guatemala_pilot_region", "guatemala/zona10": "Guatemala/Zona10/guatemala_zona10",
       "san_jose/mata_redonda": "SanJose/MataRedonda/san_jose_pilot_region", "san_jose/san_jose_sample": "SanJose/Esquivel/san_jose_esquivel",
       "santo_domingo/ensanche_quisquella": "SantoDomingo/EnsancheQuisquella/santo_domingo_pilot_region",
       "santo_domingo/santo_domingo_center": "SantoDomingo/Naco/santo_domingo_naco"}
LABEL = "survey_structural_system"
def write(g, path):
    tmp = path.with_suffix(".tmp.gpkg"); tmp.unlink(missing_ok=True)
    g.to_file(tmp, driver="GPKG", layer=path.stem); tmp.replace(path)
for key, src in SRC.items():
    s = gpd.read_file(SOURCES / f"{src}_footprint_attributes_pass.gpkg", ignore_geometry=True).drop_duplicates("id").set_index("id")
    priv = REPO / "data_private" / f"{key}.gpkg"; g = gpd.read_file(priv)
    drone = g["id"].map(s["drone_height"]).astype(float); floors = g["id"].map(s["survey_n_floors"]).astype(float)
    new = g["height"].astype(float).copy(); src_used = pd.Series("gba", index=g.index)
    m = floors.notna(); new[m] = np.maximum(floors[m] * FLOOR, MIN_H); src_used[m] = "survey"
    m = drone.notna(); new[m] = np.maximum(drone[m], MIN_H); src_used[m] = "drone"
    lab = g[LABEL].notna()
    changed = ~np.isclose(g["height"], new, equal_nan=True)
    print(f"{key}: labeled {lab.sum()}: source drone {int(((src_used=='drone')&lab).sum())}, survey {int(((src_used=='survey')&lab).sum())}, gba {int(((src_used=='gba')&lab).sum())}; "
          f"labeled changed {int((changed&lab).sum())}, unlabeled changed {int((changed&~lab).sum())}", flush=True)
    g["height"] = new; write(g, priv)
    pub_path = REPO / "data" / f"{key}.gpkg"; pub = gpd.read_file(pub_path); sv = pub[LABEL].notna()
    pub.loc[sv, "height"] = pub.loc[sv, "id"].map(g.set_index("id")["height"]).to_numpy(); write(pub, pub_path)
