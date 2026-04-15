# scripts/download_from_server.py

import subprocess
import os

SERVER = "root@86.48.21.76"
REMOTE_PATH = "/tmp/cobertura_isp.geojson"
LOCAL_PATH = "data/raw/cobertura_isp.geojson"

def export_from_django():
    """
    Ejecuta comando en servidor para exportar datos
    """
    export_script = """
cd /opt/cobertura_isp && source venv/bin/activate && python manage.py shell << EOF
from api.models import CoberturaISP
import json

cobertura = CoberturaISP.objects.all()
features = []
for c in cobertura:
    features.append({
        'type': 'Feature',
        'geometry': json.loads(c.geometry.geojson),
        'properties': {
            'proveedor': c.proveedor,
            'archivo_kmz': c.archivo_kmz,
            'descripcion': c.descripcion
        }
    })

geojson = {
    'type': 'FeatureCollection',
    'features': features
}

with open('/tmp/cobertura_isp.geojson', 'w') as f:
    json.dump(geojson, f)

print("✅ Exportado a /tmp/cobertura_isp.geojson")
EOF
    """
    
    print("🔄 Exportando datos desde servidor Django...")
    subprocess.run(["ssh", SERVER, export_script])

def download_file():
    """
    Descarga archivo del servidor
    """
    print(f"📥 Descargando {REMOTE_PATH}...")
    subprocess.run([
        "scp",
        f"{SERVER}:{REMOTE_PATH}",
        LOCAL_PATH
    ])
    
    if os.path.exists(LOCAL_PATH):
        print(f"✅ Archivo descargado: {LOCAL_PATH}")
        file_size = os.path.getsize(LOCAL_PATH) / 1024 / 1024  # MB
        print(f"   Tamaño: {file_size:.2f} MB")
    else:
        print("❌ Error al descargar archivo")

if __name__ == "__main__":
    # export_from_django()  # Descomentar si necesitas exportar primero
    download_file()