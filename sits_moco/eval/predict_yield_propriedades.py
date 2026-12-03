#!/usr/bin/env python3
"""
Predict yield at propriedade (property) level by aggregating pixel predictions inside each property polygon
(sum for total production, mean for productivity / t/ha).

Uses the same method as predict_yield_talhoes.py, but with a different set of polygons (propriedades instead of talhões).

Typical usage (no --municipalities = all propriedades in the GPKG/GeoJSON):

  predict_yield_propriedades.py --checkpoint model_best.pth --datapath /data/npy --tiffpath /data/daily_tiff --year-range 2023-2024 --propriedades-gpkg AREA_IMOVEL.gpkg --output-csv propriedades_forecasts.csv --sequencelength 45

Only pixels inside propriedades polygons are sent through the model. Valid-pixel alignment with the
.npy uses a fast direct-TIFF mask with optional cache at {muni}/{muni}.keep_mask.npy.
"""
import argparse
import torch
import geopandas as gpd
from pathlib import Path
from eval.predict_yield_talhoes import run_talhao_predictions
from datasets.feature_layout import normalize_feature_layout
from run_paths import (
    apply_run_config_to_args,
    load_latest_run_config,
    predictions_dir,
    resolve_checkpoint_path,
    run_dir_from_path,
)


def filter_propriedades(propriedades_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return propriedades_gdf[
        # Tipo de propriedade: Imóvel Rural
        (propriedades_gdf['ind_tipo'] == 'IRU') &
        # Situação do cadastro: diferente de Cancelado
        (propriedades_gdf['ind_status'] != 'CA') &
        # Condição atual da análise do registro de propriedade:
        # diferente de Cancelado por decisão administrativa
        (propriedades_gdf['des_condic'] != 'Cancelado por decisao administrativa')
    ]


def add_geo_cod_and_talhao_id(propriedades_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # Extract geo_cod and talhao_id from cod_imovel
    # Format: "state code-geo_cod-id", example: "PR-4100103-840823DC8A944C72A2C3784F7C7403B2"
    split_cod_imovel = propriedades_gdf['cod_imovel'].str.split('-', expand=True)
    propriedades_gdf['geo_cod'] = split_cod_imovel[1].astype(int)
    propriedades_gdf['talhao_id'] = split_cod_imovel.drop(columns=[1]).agg('-'.join, axis=1)
    return propriedades_gdf



def save_gpkg(propriedades_gdf: gpd.GeoDataFrame, output_path: Path, layer_name: str) -> None:
    # Save the filtered and modified GeoDataFrame to a GeoPackage
    propriedades_gdf.to_file(output_path, driver='GPKG', layer=layer_name)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Generate yield forecasts per propriedade (sum of pixels inside plot polygon)."
    )
    p.add_argument("--checkpoint", type=Path, required=True, help="model_best.pth")
    p.add_argument(
        "--datapath",
        type=Path,
        default=None,
        help="NPY root (default: training/config.json)",
    )
    p.add_argument(
        "--tiffpath",
        type=Path,
        default=Path("files/daily_tiff"),
        help="Daily TIFF root (see create_pixel_heatmap / preprocessing/clip_tiffs_to_shapefiles layout)",
    )
    p.add_argument(
        "--year-range",
        type=str,
        required=True,
        metavar="YYYY-YYYY",
        help="Season folder, e.g. 2020-2021 (must match .npy and daily TIFFs)",
    )
    p.add_argument(
        "--propriedades-gpkg",
        type=Path,
        default=None,
        help=(
            "Propriedade polygons: .gpkg or .geojson (default: benchmark/propriedades_baseline.gpkg "
            "if present, else benchmark/propriedades_baseline.geojson)"
        ),
    )
    p.add_argument(
        "--propriedades-layer",
        type=str,
        default="propriedades_baseline",
        help="Layer name inside a GeoPackage (ignored for .geojson)",
    )
    p.add_argument(
        "--baseline-csv",
        type=Path,
        default=here / "benchmark" / "produtividade_AgroIA_baseline.csv",
        help="AgroIA baseline CSV (max prod per harvest cycle for metrics)",
    )
    p.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Output CSV path (default: {run_dir}/predictions/propriedades_forecasts.csv)",
    )
    p.add_argument(
        "-seq",
        "--sequencelength",
        type=int,
        default=None,
        help="Max time-series length (default: training/config.json)",
    )
    p.add_argument(
        "--chunk-size", type=int, default=2000, help="Pixels per forward pass"
    )
    p.add_argument("-d", "--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--feature-layout",
        type=str,
        default=None,
        metavar="NAME",
        help="Override feature layout from training/config.json",
    )
    p.add_argument(
        "--municipalities",
        type=str,
        nargs="*",
        default=None,
        help="Optional IBGE filter; default = every propriedade in --propriedades-gpkg / baseline GeoJSON",
    )
    p.add_argument(
        "--reproject-tiffs",
        action="store_true",
        help="Warp each daily TIFF when building the valid-pixel mask (slow; use if fast mask misaligns).",
    )
    p.add_argument(
        "--no-mask-cache",
        action="store_true",
        help="Do not read/write {muni}.keep_mask.npy next to the municipal .npy",
    )
    args = p.parse_args()

    if args.propriedades_gpkg is None or not args.propriedades_gpkg.is_file():
        gpkg = here / "benchmark" / "propriedades_baseline.gpkg"
        geojson = here / "benchmark" / "propriedades_baseline.geojson"
        if gpkg.is_file():
            args.propriedades_gpkg = gpkg
        elif geojson.is_file():
            args.propriedades_gpkg = geojson
        else:
            raise FileNotFoundError(
                f"Neither {gpkg} nor {geojson} found; please provide valid --propriedades-gpkg"
            )

    if args.propriedades_gpkg.suffix.lower() == ".gpkg":
        propriedades_gdf = gpd.read_file(args.propriedades_gpkg, layer=args.propriedades_layer)
    else:
        propriedades_gdf = gpd.read_file(args.propriedades_gpkg)

    propriedades_gdf = filter_propriedades(propriedades_gdf)
    propriedades_gdf = add_geo_cod_and_talhao_id(propriedades_gdf)

    if args.output_csv is None:
        args.output_csv = (
            predictions_dir(run_dir_from_path(args.checkpoint), create=True)
            / "propriedades_forecasts.csv"
        )

    args.checkpoint = resolve_checkpoint_path(args.checkpoint)
    run_config = load_latest_run_config(args.checkpoint)
    apply_run_config_to_args(args, run_config)
    if args.feature_layout is not None:
        normalize_feature_layout(args.feature_layout)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args, run_config, propriedades_gdf


def main() -> None:
    args, run_config, propriedades_gdf = parse_args()
    print(
        f"Run config: {run_config['config_path']} (session {run_config['session_index']})"
    )
    # Repurpose the run_talhao_predictions function to generate yield forecasts per propriedade
    run_talhao_predictions(
        checkpoint=args.checkpoint,
        datapath=args.datapath,
        tiffpath=args.tiffpath,
        year_range=args.year_range,
        talhoes_gdf=propriedades_gdf,
        output_csv=args.output_csv,
        sequencelength=args.sequencelength,
        chunk_size=args.chunk_size,
        device=args.device,
        seed=args.seed,
        feature_layout=args.feature_layout,
        municipalities=args.municipalities,
        reproject_tiffs=args.reproject_tiffs,
        use_mask_cache=not args.no_mask_cache,
        rc=args.rc,
        interp=args.interp,
        run_config=run_config,
    )


if __name__ == "__main__":
    main()
