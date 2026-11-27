"""Inferencia ASR zero-shot sobre los fragmentos del dataset.

Cada modelo escribe ``outputs/hypotheses/<modelo>/<clase>.chunks.jsonl`` con la
hipótesis cruda por fragmento y el tiempo de inferencia, además de un
``<clase>.timing.json`` con la carga del modelo y el hardware usado. La carga
del modelo queda fuera del tiempo de inferencia para que el RTF sea comparable.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
import wave
from pathlib import Path

import pandas as pd

MODELOS = {
    "whisper-turbo": "openai/whisper-large-v3-turbo",
    "whisper-large-v3": "openai/whisper-large-v3",
    "whisper-small": "openai/whisper-small",
    "parakeet": "nvidia/parakeet-tdt-0.6b-v3",
    "canary": "nvidia/canary-1b-v2",
    "vosk": "vosk-model-small-es-0.42",
    "wav2vec2": "jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
    "speechbrain": "speechbrain/asr-wav2vec2-commonvoice-14-es",
}

WHISPER = {"whisper-turbo", "whisper-large-v3", "whisper-small"}
NEMO = {"parakeet", "canary"}


def _dispositivo(device: str | None) -> str:
    if device:
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _nombre_gpu(device: str) -> str | None:
    if device != "cuda":
        return None
    import torch

    return torch.cuda.get_device_name(0)


def cargar_modelo(
    modelo: str,
    vosk_model_dir: str | Path | None = None,
    savedir: str | Path = "pretrained_models/asr-wav2vec2-commonvoice-14-es",
    device: str | None = None,
) -> tuple[str, object]:
    """Carga un modelo y devuelve ``(tipo, objeto)`` para ``transcribir``."""
    if modelo not in MODELOS:
        raise ValueError(f"Modelo desconocido: {modelo}. Opciones: {sorted(MODELOS)}")
    disp = _dispositivo(device)

    if modelo in WHISPER:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        repo = MODELOS[modelo]
        procesador = AutoProcessor.from_pretrained(repo)
        red = AutoModelForSpeechSeq2Seq.from_pretrained(
            repo,
            dtype=torch.float16 if disp == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        ).to(disp)
        pipe = pipeline(
            "automatic-speech-recognition",
            model=red,
            tokenizer=procesador.tokenizer,
            feature_extractor=procesador.feature_extractor,
            dtype=red.dtype,
            device=disp,
        )
        return "whisper", pipe

    if modelo in NEMO:
        import nemo.collections.asr as nemo_asr

        red = nemo_asr.models.ASRModel.from_pretrained(model_name=MODELOS[modelo])
        return modelo, red.to(disp).eval()

    if modelo == "vosk":
        from vosk import Model, SetLogLevel

        SetLogLevel(-1)
        ruta = Path(vosk_model_dir) if vosk_model_dir else Path("models") / MODELOS[modelo]
        if not (ruta / "conf" / "model.conf").exists():
            raise FileNotFoundError(
                f"Faltan archivos del modelo Vosk en {ruta}; revisa vosk_model_dir"
            )
        return "vosk", Model(str(ruta))

    if modelo == "wav2vec2":
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        repo = MODELOS[modelo]
        return "wav2vec2", (
            Wav2Vec2Processor.from_pretrained(repo),
            Wav2Vec2ForCTC.from_pretrained(repo).to(disp),
        )

    from speechbrain.inference.ASR import EncoderASR

    return "speechbrain", EncoderASR.from_hparams(
        source=MODELOS[modelo],
        savedir=str(savedir),
        run_opts={"device": disp},
    )


def transcribir(tipo: str, objeto: object, ruta_audio: str | Path, device: str = "cpu") -> str:
    """Transcribe un WAV de 16 kHz mono y devuelve texto sin normalizar."""
    ruta = str(ruta_audio)
    if tipo == "whisper":
        return objeto(ruta, generate_kwargs={"language": "es", "task": "transcribe"})["text"]

    if tipo == "parakeet":
        return objeto.transcribe([ruta])[0].text

    if tipo == "canary":
        try:
            return objeto.transcribe([ruta], source_lang="es", target_lang="es")[0].text
        except TypeError:
            return objeto.transcribe([ruta])[0].text

    if tipo == "vosk":
        from vosk import KaldiRecognizer

        with wave.open(ruta, "rb") as archivo:
            if archivo.getnchannels() != 1 or archivo.getsampwidth() != 2:
                raise ValueError(f"{ruta} debe ser WAV PCM mono de 16 bits")
            recognizer = KaldiRecognizer(objeto, archivo.getframerate())
            partes: list[str] = []
            while True:
                bloque = archivo.readframes(4000)
                if not bloque:
                    break
                if recognizer.AcceptWaveform(bloque):
                    partes.append(json.loads(recognizer.Result())["text"])
            partes.append(json.loads(recognizer.FinalResult())["text"])
        return " ".join(partes)

    if tipo == "wav2vec2":
        import soundfile as sf
        import torch

        procesador, red = objeto
        audio, sr = sf.read(ruta, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        entrada = procesador(audio, sampling_rate=sr, return_tensors="pt", padding=True)
        mascara = entrada.get("attention_mask")
        with torch.inference_mode():
            args = {"attention_mask": mascara.to(device)} if mascara is not None else {}
            logits = red(entrada.input_values.to(device), **args).logits
        return procesador.batch_decode(logits.argmax(-1))[0]

    return objeto.transcribe_file(ruta)


def transcribir_temporizado(
    tipo: str, objeto: object, ruta_audio: str | Path, device: str
) -> tuple[str, float]:
    """Mide solo la inferencia, sincronizando CUDA antes y después."""
    if device == "cuda":
        import torch

        torch.cuda.synchronize()
    inicio = time.perf_counter()
    texto = transcribir(tipo, objeto, ruta_audio, device)
    if device == "cuda":
        import torch

        torch.cuda.synchronize()
    return texto, time.perf_counter() - inicio


def _carpeta_alineaciones(data_dir: Path, align_dir: object = None) -> Path:
    if isinstance(align_dir, (list, tuple, set)):
        padres = {Path(ruta).parent for ruta in align_dir}
        if len(padres) == 1:
            return padres.pop()
        raise ValueError("align_dir debe ser una carpeta o una lista de JSON en la misma carpeta")
    if align_dir:
        return Path(align_dir)
    candidatas = [
        data_dir / "alignments",
        data_dir / "outputs" / "alignments",
        data_dir.parent / "alignments",
        data_dir.parent / "outputs" / "alignments",
        data_dir.parent.parent / "outputs" / "alignments",
    ]
    return next((ruta for ruta in candidatas if ruta.is_dir()), candidatas[0])


def _inicios_por_chunk(carpeta: Path) -> dict[str, float]:
    inicios: dict[str, float] = {}
    for ruta in sorted(carpeta.glob("clase*.json")):
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        for chunk in datos.get("chunks", []):
            inicios[chunk["sample_id"]] = float(chunk["inicio"])
    return inicios


def _ruta_chunk(
    data_dir: Path, ruta_manifiesto: str, chunks_subdir: str, clase_id: str | None = None
) -> Path:
    candidato = Path(ruta_manifiesto)
    if candidato.is_absolute() and candidato.exists():
        return candidato
    opciones: list[Path] = []
    partes = candidato.parts
    if "chunks" in partes:
        opciones.append(data_dir / Path(*partes[partes.index("chunks"):]))
    if clase_id:
        opciones.append(data_dir / chunks_subdir / clase_id / candidato.name)
    opciones += [
        data_dir / chunks_subdir / candidato.name,
        data_dir / candidato,
        Path.cwd() / candidato,
    ]
    return next((ruta for ruta in opciones if ruta.exists()), opciones[0])


def _versiones() -> dict[str, str]:
    nombres = ["torch", "transformers", "vosk", "speechbrain", "jiwer", "pandas"]
    versiones: dict[str, str] = {}
    for nombre in nombres:
        try:
            versiones[nombre] = importlib.metadata.version(nombre)
        except importlib.metadata.PackageNotFoundError:
            versiones[nombre] = "no instalado"
    versiones["python"] = platform.python_version()
    return versiones


def _hash_normalizador() -> str:
    ruta = Path(__file__).with_name("text_normalizer.py") if "__file__" in globals() else Path("text_normalizer.py")
    if ruta.exists():
        return hashlib.sha256(ruta.read_bytes()).hexdigest()
    return "embebido"


def ejecutar_modelo(
    modelo: str,
    data_dir: str | Path = ".",
    manifiesto: str = "dataset_manifest.csv",
    chunks_subdir: str = "chunks",
    align_dir: object = None,
    output_dir: str | Path = "outputs/hypotheses",
    vosk_model_dir: str | Path | None = None,
    savedir: str | Path = "pretrained_models/asr-wav2vec2-commonvoice-14-es",
    clases: list[str] | None = None,
    device: str | None = None,
    overwrite: bool = False,
) -> list[dict]:
    """Ejecuta un modelo sobre todos los fragmentos, reanudando lo ya hecho."""
    data_dir = Path(data_dir)
    salida = Path(output_dir) / modelo
    salida.mkdir(parents=True, exist_ok=True)
    disp = _dispositivo(device)
    if modelo == "vosk":
        disp = "cpu"

    tabla = pd.read_csv(data_dir / manifiesto)
    if clases:
        seleccion = {clase.strip() for clase in clases}
        tabla = tabla[tabla["clase_id"].isin(seleccion)]
    tabla = tabla.sort_values(["clase_id", "sample_id"])
    inicios = _inicios_por_chunk(_carpeta_alineaciones(data_dir, align_dir))

    inicio_carga = time.perf_counter()
    tipo, objeto = cargar_modelo(modelo, vosk_model_dir, savedir, disp)
    duracion_carga = time.perf_counter() - inicio_carga
    configuracion = {
        "modelo": modelo,
        "repo_o_id": MODELOS[modelo],
        "device": disp,
        "gpu": _nombre_gpu(disp),
        "t_carga_seg": round(duracion_carga, 3),
        "versiones": _versiones(),
        "normalizador_sha256": _hash_normalizador(),
    }
    (Path(output_dir) / "run_config.json").write_text(
        json.dumps(configuracion, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    resultados: list[dict] = []
    for clase_id, grupo in tabla.groupby("clase_id", sort=True):
        destino = salida / f"{clase_id}.chunks.jsonl"
        if overwrite and destino.exists():
            destino.unlink()
        existentes: set[str] = set()
        if destino.exists():
            existentes = {
                json.loads(linea)["sample_id"]
                for linea in destino.read_text(encoding="utf-8").splitlines()
                if linea.strip()
            }
        procesados = 0
        vacios = 0
        with destino.open("a", encoding="utf-8") as manejador:
            for fila in grupo.itertuples():
                if fila.sample_id in existentes:
                    continue
                ruta_audio = _ruta_chunk(data_dir, fila.ruta_audio, chunks_subdir, clase_id)
                texto, duracion = transcribir_temporizado(tipo, objeto, ruta_audio, disp)
                if not texto.strip():
                    vacios += 1
                registro = {
                    "sample_id": fila.sample_id,
                    "clase_id": clase_id,
                    "inicio": inicios.get(fila.sample_id, 0.0),
                    "ruta_audio": str(ruta_audio),
                    "hypothesis_raw": texto,
                    "vacio": not texto.strip(),
                    "t_infer_seg": round(duracion, 6),
                    "device": disp,
                }
                manejador.write(json.dumps(registro, ensure_ascii=False) + "\n")
                procesados += 1
        (salida / f"{clase_id}.timing.json").write_text(
            json.dumps(configuracion, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        resultados.append(
            {"clase_id": clase_id, "chunks": len(grupo), "procesados": procesados, "vacios": vacios}
        )
        print(f"{modelo}/{clase_id}: {procesados} nuevos de {len(grupo)} fragmentos, {vacios} vacíos")

    print(
        f"Resumen {modelo}: {sum(r['procesados'] for r in resultados)} hipótesis nuevas, "
        f"{sum(r['vacios'] for r in resultados)} vacías, "
        f"carga={duracion_carga:.2f}s, device={disp}"
    )
    return resultados


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera hipótesis ASR por fragmento.")
    parser.add_argument("--modelo", required=True, choices=sorted(MODELOS))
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

    ejecutar_modelo(
        modelo=args.modelo,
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
