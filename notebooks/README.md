# Reconstruccion de Segmentos de Fibra Optica con Deep Learning

**Universidad EAFIT — Redes Neuronales y Aprendizaje Profundo**  
**Equipo 7**

> **Nota:** Este README es una guia resumida de lo que hicimos y como esta organizado el proyecto. No reemplaza el documento tecnico ni el informe final del curso — para eso hay que revisar los notebooks directamente, que tienen todo el detalle de las decisiones, el codigo y los resultados.

---

## De que va el proyecto

Tenemos acceso a los datos de infraestructura de fibra optica de varios ISPs en Antioquia — cables, nodos, zonas de cobertura. El problema es que esos datos tienen huecos: zonas donde el ISP sabe que tiene fibra pero no tiene el trazado registrado en el sistema.

Queremos un modelo que, dado lo que si conocemos de una zona, reconstruya los segmentos faltantes. No es clasificacion ni deteccion de objetos — es reconstruccion de infraestructura lineal en imagenes geograficas. La diferencia importa porque las rutas de fibra tienen continuidad topologica: un cable que entra por el sur de un tile probablemente sale por el norte siguiendo una via primaria o el rio. Eso es lo que el modelo tiene que aprender a explotar.

---

## Datos

Los datos vienen de un servidor PostGIS donde la empresa cliente tiene cargados los KMZ de varios ISPs (Fibra Optica Antioquia, Somos Medellin, Avidtel, Technet, Starnet, entre otros). En total son 15,049 registros con tres tipos de geometria:

- **LineString / MultiLineString:** el trazado fisico del cable
- **Point / MultiPoint:** nodos de empalme y gabinetes
- **Polygon / MultiPolygon:** zonas de cobertura declarada

El 95% son puntos. Solo Medellin tiene suficientes rutas lineales para entrenar algo razonable — eso determino casi todo el diseño del experimento.

**Que no esta en el repo:** los archivos de datos (`data/raw/`, `data/processed/`) y el modelo entrenado (`models/*.pth`) no estan versionados. Los datos son confidenciales y el modelo pesa demasiado. Si necesitas correr el pipeline desde cero hay que tener acceso al servidor PostGIS o al archivo `cobertura_isp.geojson`.

---

## Estructura del proyecto

```
cobertura_isp_ml/
├── notebooks/
│   ├── 01_carga_exploracion.ipynb       # Carga datos, define area de estudio
│   ├── 02_preprocesamiento.ipynb        # Canales de contexto, grid de tiles
│   ├── 03_rasterizacion_dataset.ipynb   # Genera imagenes .npy
│   ├── 04_entrenamiento_unet.ipynb      # Entrena la Attention U-Net
│   └── 05_test_geografico_norte.ipynb   # Test en zona no vista + analisis de gap
├── src/
│   ├── dataset.py                       # FibraDataset + metricas F1/Precision/Recall
│   └── models.py                        # ConvBlock, AttentionGate, AttentionUNet
├── results/
│   ├── unet_curves.png                  # Curvas de entrenamiento
│   ├── unet_ejemplos.png                # Reconstrucciones en test set
│   ├── unet_metricas.csv                # Metricas por tile del test set
│   ├── norte_*.png                      # Resultados del test geografico
│   └── norte_gap_analysis.csv           # Curva F1 vs gap ratio
└── data/
    ├── raw/                             # KMZs, capas OSM, SRTM (no versionado)
    └── processed/                       # GeoJSONs, tiles .npy (no versionado)
```

---

## Como lo hicimos — resumen del pipeline

### NB01 — Area de estudio

Cargamos los datos, normalizamos los nombres de proveedores (habia problemas de encoding unicode) y definimos el area de estudio. Solo usamos el Valle de Aburra — el Oriente antioqueño no tiene Metro ni rio Medellin, y agregar esa zona le quitaba sentido a los canales de contexto.

Para el test geografico dividimos Medellin por latitud 6.25. La zona norte quedo reservada completamente — ningun tile de esa zona entro al entrenamiento ni a la validacion.

### NB02 — Canales de contexto

La idea clave del proyecto es que la fibra no va por cualquier lado. Va por donde el Metro tiene ductos, por donde corre el rio, por las vias primarias. Agregamos cuatro canales de contexto descargados de OSM y de la NASA:

| Canal | Fuente | Por que importa |
|---|---|---|
| Metro y Tranvia | OSM | ISPs usan ductos del Metro |
| Hidrografia | OSM | La fibra sigue el fondo del valle |
| Vias primarias | OSM | El 95% de la fibra va por estas vias |
| Elevacion SRTM | NASA/OpenTopography | La fibra evita laderas empinadas |

El grid de tiles es de 2x2 km, 128x128 pixeles, 15.6 m/pixel. Quedaron 45 tiles validos de entrenamiento despues de excluir la zona norte.

### NB03 — Dataset

Cada tile se convierte en dos arrays numpy: el target de 7 canales (fibra + contexto) y la entrada de 8 canales (fibra con un hueco rectangular del 30% + mascara del gap). La mascara le dice al modelo exactamente donde reconstruir — no es trampa, en el caso real el ISP sabe que zonas no tiene registradas.

Augmentation x8 (4 rotaciones + flip) deja 360 imagenes. Split por tile_id para evitar data leakage: 264 train / 48 val / 48 test.

### NB04 — Entrenamiento

Arquitectura: Attention U-Net con Deep Supervision. 31 millones de parametros.

El modelo tiene tres componentes que justificamos directamente con las lecturas del curso:
- **Attention Gates** (Lecture 13): el decoder le pregunta al encoder donde mirar, suprimiendo el fondo y amplificando las regiones de fibra
- **Focal Loss con gamma=2** (Lecture 6): el fondo es el 97.7% de cada imagen — sin esto el modelo aprende a predecir todo negro y obtiene accuracy alto sin aprender nada
- **Deep Supervision** (Lectures 6 y 9): salidas auxiliares en D4, D3 y D2 propagan gradientes directamente a capas profundas

Resultados en el test set (interpolacion, gap=30%):

| Metrica | Valor |
|---|---|
| Precision | 0.874 |
| Recall | 0.718 |
| F1 | 0.770 |
| Correlacion F1 vs densidad de fibra | -0.091 |

La correlacion de -0.091 es el resultado mas importante — significa que el modelo funciona igual de bien en tiles con poca fibra visible que en tiles densos. El baseline anterior tenia -0.769.

### NB05 — Test geografico y analisis de gap

Dos experimentos sobre la zona norte de Medellin — zona que el modelo nunca vio.

**Experimento 1: extrapolacion con gap=100%**

Le ocultamos toda la fibra al modelo y le pedimos que reconstruya usando solo el contexto geografico. El modelo produce predicciones con valores 0.1-0.3 (vs 0.7-0.99 en zona conocida) — menor confianza, lo cual tiene sentido. Con umbral=0.15 obtenemos F1=0.029. Con umbral=0.5 todo es cero.

**Experimento 2: curva F1 vs gap ratio**

| Gap | F1 |
|---|---|
| 10% | 0.850 |
| 20% | 0.722 |
| 30% | 0.619 |
| 40% | 0.539 |
| 50% | 0.463 |
| 60%+ | < 0.37 |
| 100% | 0.233 |

El rango operacional util es gaps de hasta 40-45%. El modelo fue entrenado con 30% pero generaliza bien al rango 10-50%.

---

## Metricas — por que no usamos PSNR ni SSIM

En una version anterior usabamos PSNR y SSIM. El problema es que ambas miden sobre todos los pixeles, incluyendo el fondo negro que es el 97.7% de cada imagen. Un modelo que predice todo negro obtiene SSIM alto sin aprender nada.

Las metricas que usamos evaluan solo los pixeles de fibra:

- **Precision = TP/(TP+FP):** cuanto de lo que predice es correcto
- **Recall = TP/(TP+FN):** cuanto de la fibra real recupera
- **F1 = 2·P·R/(P+R):** balance entre las dos

---

## Limitaciones que encontramos

Siendo honestos, el modelo tiene tres casos donde falla y que vale la pena entender antes de usarlo en produccion:

**Gap total en zona desconocida.** Si no hay absolutamente nada de fibra visible y la zona nunca fue vista en entrenamiento, el modelo produce una mancha difusa — sabe aproximadamente donde hay infraestructura pero no puede trazar el cable. Esto lo vimos claramente en el norte de Medellin. No es un fallo del modelo en si, es un limite fisico: sin ningun punto de referencia de fibra, el contexto geografico solo da informacion parcial.

**Demasiadas vias primarias.** En el norte de Medellin hay tanta red vial primaria que el modelo no puede decidir por cual va el cable. En el sur, donde entreno, habia menos opciones y la correlacion con el Metro y el rio era mas clara. Mas contexto no siempre ayuda.

**El dataset es mayormente puntos.** El 95% de los registros son nodos sueltos, no rutas. El modelo aprende mejor de los LineStrings — que son los que representan el cable fisico — pero hay pocos. Si los ISPs registraran mejor el trazado de sus redes, el modelo mejoraria bastante.

---

## Como correr el pipeline

Requiere el archivo `data/raw/cobertura_isp.geojson` que no esta en el repo.

```bash
# Crear entorno
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Correr en orden
jupyter notebook notebooks/01_carga_exploracion.ipynb
jupyter notebook notebooks/02_preprocesamiento.ipynb
jupyter notebook notebooks/03_rasterizacion_dataset.ipynb
jupyter notebook notebooks/04_entrenamiento_unet.ipynb
jupyter notebook notebooks/05_test_geografico_norte.ipynb
```

Cada notebook borra y regenera los archivos de `data/processed/` — hay que correrlos en orden desde el principio si se cambia algo en el NB01 o NB02.

---

## Dependencias principales

```
torch >= 2.0
geopandas
rasterio
osmnx
numpy
pandas
matplotlib
shapely
pyproj
pillow
```

---

*Este README fue escrito como guia de navegacion del repositorio. El documento tecnico con el analisis completo, la justificacion de cada decision y los resultados detallados esta en los notebooks.*