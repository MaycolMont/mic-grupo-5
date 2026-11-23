"""CLI para ejecutar uno o los ocho modelos ASR sobre el dataset segmentado."""

from __future__ import annotations

import argparse

try:
    from src.inference import MODELOS, ejecutar_modelo
except ImportError:
    from inference import MODELOS, ejecutar_modelo


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera hipótesis ASR por modelo.")
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--modelo", choices=sorted(MODELOS), help="Modelo individual.")
    grupo.add_argument("--all", action="store_true", help="Ejecuta los ocho modelos en secuencia.")
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--manifiesto", default="dataset_manifest.csv")
    parser.add_argument("--chunks-subdir", default="chunks")
    parser.add_argument("--align-dir", default=None)
    parser.add_argument("--output-dir", default="outputs/hypotheses")
    parser.add_argument("--vosk-model-dir", default=None)
    parser.add_argument("--savedir", default="pretrained_models/asr-wav2vec2-commonvoice-14-es")
    parser.add_argument("--classes", nargs="*", dest="clases", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    modelos = list(MODELOS) if args.all else [args.modelo]
    for modelo in modelos:
        ejecutar_modelo(
            modelo=modelo,
            data_dir=args.data_dir,
            manifiesto=args.manifiesto,
            chunks_subdir=args.chunks_subdir,
            align_dir=args.align_dir,
            output_dir=args.output_dir,
            vosk_model_dir=args.vosk_model_dir,
            savedir=args.savedir,
            clases=args.clases,
            device=args.device,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
