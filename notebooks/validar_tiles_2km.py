"""
Script de validacion rapida: cuantos tiles de 2km x 2km quedan con fibra
Ejecutar antes del Notebook 03 para decidir umbral minimo.

Uso:
    python validar_tiles_2km.py
"""

import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import box
from pathlib import Path

PROCESSED_DIR = Path('../data/processed')
RAW_DIR       = Path('../data/raw')
CRS_METROS    = 'EPSG:3857'
TILE_SIZE_M   = 2000  # 2 km

print("Cargando datos...")
dentro    = gpd.read_file(PROCESSED_DIR / 'cobertura_dentro.geojson').to_crs(CRS_METROS)
antioquia = gpd.read_file(RAW_DIR / 'antioquia_bounds.geojson').to_crs(CRS_METROS)

# Generar grid 2x2 km
bb = antioquia.total_bounds
minx, miny, maxx, maxy = bb

cols = np.arange(minx, maxx, TILE_SIZE_M)
rows = np.arange(miny, maxy, TILE_SIZE_M)

print(f"Grid bruto: {len(cols)} x {len(rows)} = {len(cols)*len(rows):,} tiles")

tiles = []
tid = 0
for y in rows:
    for x in cols:
        tiles.append({'tile_id': tid, 'geometry': box(x, y, x+TILE_SIZE_M, y+TILE_SIZE_M)})
        tid += 1

grid = gpd.GeoDataFrame(tiles, crs=CRS_METROS)

# Filtrar los que intersectan Antioquia
grid_ant = gpd.sjoin(grid, antioquia[['geometry']], how='inner', predicate='intersects')
grid_ant = grid_ant.drop_duplicates('tile_id').reset_index(drop=True)
print(f"Tiles sobre Antioquia: {len(grid_ant):,}")

# Contar registros de fibra por tile
fibra_en_tile = gpd.sjoin(
    dentro[['geometry']],
    grid_ant[['tile_id', 'geometry']],
    how='inner',
    predicate='intersects'
)
conteo = fibra_en_tile.groupby('tile_id').size().reset_index(name='n')
grid_ant = grid_ant.merge(conteo, on='tile_id', how='left')
grid_ant['n'] = grid_ant['n'].fillna(0).astype(int)

tiles_con_fibra = grid_ant[grid_ant['n'] > 0]

print("\n--- RESULTADOS CON TILE 2 km x 2 km ---")
print(f"Tiles con al menos 1 registro : {len(tiles_con_fibra):,}")
print(f"Mediana registros/tile        : {tiles_con_fibra['n'].median():.1f}")
print(f"Media registros/tile          : {tiles_con_fibra['n'].mean():.1f}")
print(f"Max registros en un tile      : {tiles_con_fibra['n'].max():,}")

print("\nDistribucion por umbral minimo:")
print(f"{'Umbral':>8} | {'Tiles':>6} | {'% del total':>11}")
print("-" * 32)
for umbral in [1, 2, 5, 10, 20, 30]:
    n = (tiles_con_fibra['n'] >= umbral).sum()
    pct = n / len(tiles_con_fibra) * 100
    print(f"{umbral:>8} | {n:>6} | {pct:>10.1f}%")

# Mapa de densidad
fig, ax = plt.subplots(figsize=(10, 9))
antioquia.plot(ax=ax, facecolor='#ecf0f1', edgecolor='black', linewidth=1.5, alpha=0.5)
tiles_con_fibra.plot(
    ax=ax, column='n', cmap='YlOrRd', alpha=0.8,
    edgecolor='gray', linewidth=0.2, legend=True,
    legend_kwds={'label': 'Registros por tile (2x2 km)', 'shrink': 0.7}
)
ax.set_title('Densidad de fibra - tiles 2 km x 2 km', fontsize=13, fontweight='bold')
ax.set_xlabel('X (metros, EPSG:3857)')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(PROCESSED_DIR / 'tiles_2km_densidad.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nMapa guardado: data/processed/tiles_2km_densidad.png")
