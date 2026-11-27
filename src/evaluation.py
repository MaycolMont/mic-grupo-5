"""Cálculo de métricas, pruebas estadísticas y benchmark final.

Lee las hipótesis generadas por :mod:`src.inference`, calcula WER y RTF por
audio y modelo, aplica Friedman/Nemenyi/Kendall/Spearman y escribe los
resultados en ``outputs/metrics``.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
from scipy import stats

try:
    from src.text_normalizer import normalizar_texto
except ImportError:
    from text_normalizer import normalizar_texto

COLUMNAS = [
    "modelo",
    "clase_id",
    "S",
    "D",
    "I",
    "N",
    "wer_pct",
    "t_computo_seg",
    "t_audio_seg",
    "rtf",
    "n_chunks",
]


def _carpeta_gt(data_dir: Path) -> Path:
    directa = data_dir / "transcripts_gt_norm"
    if directa.is_dir():
        return directa
    for base in (data_dir, data_dir.parent):
        for candidata in sorted(base.glob("transcripts_gt_norm-*")):
            interna = candidata / "transcripts_gt_norm"
            if interna.is_dir():
                return interna
    raise FileNotFoundError(f"No se encontró transcripts_gt_norm en {data_dir}")


def cargar_referencias(data_dir: Path, alineaciones: dict[str, dict]) -> dict[str, str]:
    """Devuelve la referencia normalizada de cada clase."""
    carpeta = _carpeta_gt(data_dir)
    referencias: dict[str, str] = {}
    for clase_id, datos in alineaciones.items():
        ruta = carpeta / f"{datos['audio_stem']}.txt"
        if not ruta.exists():
            ruta = data_dir / "clean_texts" / f"{clase_id}.txt"
        if not ruta.exists():
            raise FileNotFoundError(f"Falta referencia para {clase_id}")
        referencias[clase_id] = normalizar_texto(ruta.read_text(encoding="utf-8"))
    return referencias


def calcular_wer(referencia: str, hipotesis: str) -> dict[str, int | float]:
    """Calcula S, D, I, N y WER con jiwer sobre texto ya normalizado."""
    resultado = jiwer.process_words(referencia, hipotesis)
    return {
        "S": resultado.substitutions,
        "D": resultado.deletions,
        "I": resultado.insertions,
        "N": resultado.hits + resultado.substitutions + resultado.deletions,
        "wer_pct": 100.0 * resultado.wer,
    }


def leer_hipotesis(ruta: Path, esperados: list[str]) -> list[dict]:
    """Valida que la hipótesis esté completa y en orden temporal."""
    filas = [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines() if linea.strip()]
    if [fila["sample_id"] for fila in sorted(filas, key=lambda x: x["inicio"])] != esperados:
        raise ValueError(f"Chunks incompletos o desordenados en {ruta}")
    return sorted(filas, key=lambda x: x["inicio"])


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


def calcular_metricas(
    data_dir: str | Path = ".",
    hyp_dir: str | Path = "outputs/hypotheses",
    align_dir: object = None,
    output_dir: str | Path = "outputs/metrics",
    manifiesto: str = "dataset_manifest.csv",
) -> pd.DataFrame:
    """Escribe ``wer_rtf_per_audio.csv`` con una fila por modelo y audio."""
    data_dir = Path(data_dir)
    hyp_dir = Path(hyp_dir)
    align_dir = _carpeta_alineaciones(data_dir, align_dir)
    salida = Path(output_dir)
    salida.mkdir(parents=True, exist_ok=True)

    alineaciones = {
        ruta.stem: json.loads(ruta.read_text(encoding="utf-8"))
        for ruta in sorted(align_dir.glob("clase*.json"))
    }
    referencias = cargar_referencias(data_dir, alineaciones)
    tabla = pd.read_csv(data_dir / manifiesto)
    esperados = {
        clase: grupo.sort_values("sample_id")["sample_id"].tolist()
        for clase, grupo in tabla.groupby("clase_id")
    }

    filas: list[dict] = []
    for modelo_dir in sorted(carpeta for carpeta in hyp_dir.iterdir() if carpeta.is_dir()):
        for clase_id in sorted(alineaciones):
            ruta = modelo_dir / f"{clase_id}.chunks.jsonl"
            if not ruta.exists():
                raise FileNotFoundError(f"Faltan hipótesis: {ruta}")
            fragmentos = leer_hipotesis(ruta, esperados[clase_id])
            hipotesis = normalizar_texto(" ".join(f.get("hypothesis_raw", "") for f in fragmentos))
            wer = calcular_wer(referencias[clase_id], hipotesis)
            t_computo = sum(float(f["t_infer_seg"]) for f in fragmentos)
            t_audio = float(alineaciones[clase_id]["duracion_audio_seg"])
            filas.append(
                {
                    "modelo": modelo_dir.name,
                    "clase_id": clase_id,
                    **wer,
                    "t_computo_seg": round(t_computo, 3),
                    "t_audio_seg": t_audio,
                    "rtf": t_computo / t_audio,
                    "n_chunks": len(fragmentos),
                }
            )
    metricas = pd.DataFrame(filas, columns=COLUMNAS)
    metricas.to_csv(salida / "wer_rtf_per_audio.csv", index=False)
    print(f"Métricas: {len(metricas)} filas -> {salida / 'wer_rtf_per_audio.csv'}")
    return metricas


def matriz(metricas: pd.DataFrame, columna: str) -> pd.DataFrame:
    """Matriz de 9 audios x 8 modelos, requerida por Friedman y Nemenyi."""
    tabla = metricas.pivot(index="clase_id", columns="modelo", values=columna)
    if bool(tabla.isna().to_numpy().any()):
        raise ValueError("El diseño pareado exige resultados completos para todos los modelos")
    return tabla


def friedman(tabla: pd.DataFrame) -> dict[str, float | bool]:
    """Prueba de Friedman con tamaño del efecto W de Kendall."""
    chi2, pvalor = stats.friedmanchisquare(*tabla.to_numpy().T)
    n, k = tabla.shape
    w = float(np.clip(chi2 / (n * (k - 1)), 0.0, 1.0))
    return {"chi2": float(chi2), "pvalue": float(pvalor), "kendall_W": w, "significativo": bool(pvalor < 0.05)}


def nemenyi(tabla: pd.DataFrame, alpha: float = 0.05) -> tuple[pd.Series, pd.DataFrame, float]:
    """Rangos promedio, matriz de p-values y diferencia crítica."""
    n, k = tabla.shape
    rangos = tabla.rank(axis=1).mean(axis=0).sort_values()
    base = math.sqrt(k * (k + 1) / (6 * n))
    critica_rango = float(stats.studentized_range.ppf(1 - alpha, k, np.inf))
    diferencia_critica = critica_rango / math.sqrt(2.0) * base
    pvalores = pd.DataFrame(1.0, index=rangos.index, columns=rangos.index)
    for a, b in combinations(rangos.index, 2):
        q = abs(rangos[a] - rangos[b]) / base
        p = float(stats.studentized_range.sf(q * math.sqrt(2.0), k, np.inf))
        pvalores.loc[a, b] = pvalores.loc[b, a] = p
    return rangos, pvalores, diferencia_critica


def spearman(
    metricas: pd.DataFrame,
    manifiesto: pd.DataFrame,
    referencias: dict[str, str],
    alineaciones: dict[str, dict],
) -> pd.DataFrame:
    """Correlación de Spearman entre métricas, SNR y velocidad de locución."""
    por_clase = manifiesto.groupby("clase_id").agg(
        duracion=("duracion_seg", "sum"), ruido=("nivel_ruido_snr", "mean")
    )
    covariables = pd.DataFrame(
        {
            "snr_db": por_clase["ruido"],
            "ppm": {
                clase: len(texto.split()) / (alineaciones[clase]["duracion_audio_seg"] / 60)
                for clase, texto in referencias.items()
            },
        }
    )
    filas: list[dict] = []
    for modelo, grupo in metricas.groupby("modelo"):
        for columna in ("wer_pct", "rtf"):
            for covariable in ("snr_db", "ppm"):
                x = covariables.loc[grupo["clase_id"], covariable]
                rho, pvalor = stats.spearmanr(x, grupo[columna])
                filas.append(
                    {
                        "modelo": modelo,
                        "metrica": columna,
                        "covariable": covariable,
                        "rho": float(rho),
                        "pvalue": float(pvalor),
                    }
                )
    return pd.DataFrame(filas)


def seleccionar(
    tabla_wer: pd.DataFrame,
    tabla_rtf: pd.DataFrame,
    pvalores_wer: pd.DataFrame,
) -> dict:
    """Aplica el criterio de selección de tres pasos del artículo."""
    rangos, _, _ = nemenyi(tabla_wer)
    rtf_medio = tabla_rtf.mean(axis=0)
    elegibles = [modelo for modelo in tabla_wer.columns if rtf_medio[modelo] < 1]
    limitacion = None
    if not elegibles:
        elegibles = list(tabla_wer.columns)
        limitacion = "Ningún modelo alcanzó RTF < 1"
    referente = min(elegibles, key=lambda modelo: rangos[modelo])
    grupo = [
        modelo
        for modelo in elegibles
        if modelo == referente or pvalores_wer.loc[referente, modelo] >= 0.05
    ]
    ganador = min(grupo, key=lambda modelo: rtf_medio[modelo])
    return {
        "referente": referente,
        "grupo_superior": grupo,
        "seleccionado": ganador,
        "rtf_medio": float(rtf_medio[ganador]),
        "limitacion": limitacion,
    }


def evaluar(
    data_dir: str | Path = ".",
    hyp_dir: str | Path = "outputs/hypotheses",
    align_dir: object = None,
    output_dir: str | Path = "outputs/metrics",
    manifiesto: str = "dataset_manifest.csv",
) -> dict:
    """Genera todas las tablas de métricas y el benchmark final."""
    data_dir = Path(data_dir)
    salida = Path(output_dir)
    salida.mkdir(parents=True, exist_ok=True)
    metricas = calcular_metricas(data_dir, hyp_dir, align_dir, salida, manifiesto)

    alineaciones = {
        ruta.stem: json.loads(ruta.read_text(encoding="utf-8"))
        for ruta in sorted(_carpeta_alineaciones(data_dir, align_dir).glob("clase*.json"))
    }
    referencias = cargar_referencias(data_dir, alineaciones)
    tabla_manifiesto = pd.read_csv(data_dir / manifiesto)

    descriptivo = metricas.groupby("modelo").agg(
        wer_media=("wer_pct", "mean"),
        wer_mediana=("wer_pct", "median"),
        wer_de=("wer_pct", "std"),
        rtf_medio=("rtf", "mean"),
        rtf_mediana=("rtf", "median"),
        rtf_de=("rtf", "std"),
    )
    descriptivo.to_csv(salida / "descriptivo.csv")

    resultados: dict[str, object] = {}
    pvalores_wer = pd.DataFrame()
    for columna, etiqueta in (("wer_pct", "wer"), ("rtf", "rtf")):
        tabla = matriz(metricas, columna)
        prueba = friedman(tabla)
        pd.DataFrame([prueba]).to_csv(salida / f"friedman_{etiqueta}.csv", index=False)
        rangos, pvalores, critica = nemenyi(tabla)
        pd.DataFrame({"rango_promedio": rangos}).to_csv(salida / f"rangos_{etiqueta}.csv")
        pvalores.to_csv(salida / f"nemenyi_{etiqueta}.csv")
        resultados[etiqueta] = {**prueba, "diferencia_critica": critica}
        if etiqueta == "wer":
            pvalores_wer = pvalores

    tabla_wer = matriz(metricas, "wer_pct")
    tabla_rtf = matriz(metricas, "rtf")
    pd.DataFrame([resultados["wer"], resultados["rtf"]], index=["wer", "rtf"]).to_json(
        salida / "friedman.json", orient="index", indent=2
    )
    spearman(metricas, tabla_manifiesto, referencias, alineaciones).to_csv(
        salida / "spearman.csv", index=False
    )
    benchmark = seleccionar(tabla_wer, tabla_rtf, pvalores_wer)
    (salida / "benchmark.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Modelo seleccionado: {benchmark['seleccionado']}")
    return benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa hipótesis ASR y construye el benchmark.")
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--hyp-dir", default="outputs/hypotheses")
    parser.add_argument("--align-dir", default=None)
    parser.add_argument("--output-dir", default="outputs/metrics")
    parser.add_argument("--manifiesto", default="dataset_manifest.csv")
    args = parser.parse_args()
    evaluar(args.data_dir, args.hyp_dir, args.align_dir, args.output_dir, args.manifiesto)


if __name__ == "__main__":
    main()
