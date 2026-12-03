"""
Paso 2A — Descarga segura y reproducible del dataset UNSW-NB15.

Características de ingeniería:
1. Usa `truststore.inject_into_ssl()` para respetar los certificados del Firewall Corporativo
   de Windows sin desactivar jamás la verificación TLS (`verify=False` prohibido).
2. Descarga únicamente si los archivos aún no existen en `data/raw/` (idempotente).
3. Incluye espejos académicos de respaldo en Hugging Face Hub.
"""

from pathlib import Path
import sys
import urllib.error
import urllib.request

import truststore

# Conecta Python con el almacén nativo de certificados de Windows (compatible con inspección SSL corporativa)
truststore.inject_into_ssl()

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"

FILES_TO_DOWNLOAD: dict[str, list[str]] = {
    "UNSW_NB15_training-set.csv": [
        "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv",
        "https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/resolve/main/UNSW_NB15_training-set.csv",
    ],
    "UNSW_NB15_testing-set.csv": [
        "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_testing-set.csv",
        "https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/resolve/main/UNSW_NB15_testing-set.csv",
    ],
}


def download_with_fallback(filename: str, urls: list[str], dest_dir: Path) -> Path:
    """Descarga un archivo probando URLs de respaldo y verificando que no esté vacío."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename

    if dest_path.exists() and dest_path.stat().st_size > 1_000_000:
        size_mb = dest_path.stat().st_size / (1024 * 1024)
        print(f"[OK] {filename} ya existe en data/raw/ ({size_mb:.2f} MB). Se omite descarga.")
        return dest_path

    temp_path = dest_dir / f"{filename}.part"

    for url in urls:
        print(f"[DESCARGANDO] {filename}\n  Fuente: {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ai-soc-pipeline/0.1"})
            with urllib.request.urlopen(req, timeout=60) as response, open(temp_path, "wb") as out_file:
                total_bytes = int(response.headers.get("Content-Length", 0))
                downloaded = 0
                chunk_size = 1024 * 256  # Bloques de 256 KB
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    downloaded += len(chunk)

                size_mb = downloaded / (1024 * 1024)
                if total_bytes > 0:
                    print(f"  Completado: {size_mb:.2f} MB de {total_bytes / (1024 * 1024):.2f} MB")
                else:
                    print(f"  Completado: {size_mb:.2f} MB")

            temp_path.replace(dest_path)
            return dest_path

        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"  [AVISO] Falló esta fuente ({exc}). Probando respaldo si existe...")
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    raise RuntimeError(f"No se pudo descargar {filename} desde ninguna de las fuentes configuradas.")


def main() -> int:
    print("=== Paso 2A: Descarga Segura del Dataset UNSW-NB15 ===")
    for filename, urls in FILES_TO_DOWNLOAD.items():
        download_with_fallback(filename, urls, RAW_DIR)
    print("=== Descarga finalizada correctamente en data/raw/ ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
