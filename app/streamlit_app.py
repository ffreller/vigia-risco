"""VigIA-Risco Public Web Dashboard for Municipal Defesas Civis & Researchers (Hugging Face Spaces / Local)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from vigia_risco.cli import run_municipal_audit
from vigia_risco.config import CLASS_COLORS_HEX, CLASS_NAMES
from vigia_risco.data.sgb_client import SGBRiskClient

st.set_page_config(
    page_title="VigIA-Risco | Triagem Satelital para Defesa Civil",
    page_icon="🛰️",
    layout="wide",
)

BRAZIL_UFS = [
    "PE", "RJ", "SP", "MG", "RS", "SC", "ES", "BA", "PR", "CE", "AL", "PB", "RN", "PA", "AM",
]


@st.cache_data(ttl=3600, show_spinner=False)
def cached_list_cities(uf: str) -> list[dict]:
    try:
        return SGBRiskClient(timeout=12).list_municipalities(uf)
    except Exception:
        return []


def render_chip_figure(chip, pred_sem: np.ndarray) -> plt.Figure:
    """Render 4-panel visual diagnostic: T1 Optical, T2 Optical, 2.5m Change Overlay, and DEM Slope."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), constrained_layout=True)

    if chip.has_cbers_t1 and float(chip.cbers_t1.max()) > 0:
        rgb_t1 = np.clip(chip.cbers_t1[[2, 1, 0]].transpose(1, 2, 0) * 1.4, 0, 1)
        t1_title = "T1 — CBERS-4A WPM (2.5 m)"
    else:
        rgb_t1 = np.clip(chip.s2_t1[[2, 1, 0]].transpose(1, 2, 0) * 2.8, 0, 1)
        t1_title = "T1 — Sentinel-2 L2A (10 m)"

    if chip.has_cbers_t2 and float(chip.cbers_t2.max()) > 0:
        rgb_t2 = np.clip(chip.cbers_t2[[2, 1, 0]].transpose(1, 2, 0) * 1.4, 0, 1)
        t2_title = "T2 — CBERS-4A WPM (2.5 m)"
    else:
        rgb_t2 = np.clip(chip.s2_t2[[2, 1, 0]].transpose(1, 2, 0) * 2.8, 0, 1)
        t2_title = "T2 — Sentinel-2 L2A (10 m)"

    axes[0].imshow(rgb_t1)
    axes[0].set_title(t1_title, fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(rgb_t2)
    axes[1].set_title(t2_title, fontsize=10, fontweight="bold")
    axes[1].axis("off")

    # Overlay 2.5m semantic change classes over dimmed T2 image + sector boundary contour
    base_512 = (
        rgb_t2
        if rgb_t2.shape[0] == 512
        else np.repeat(np.repeat(rgb_t2, 4, axis=0), 4, axis=1)
    )
    overlay = base_512 * 0.65
    palette = {1: np.array([0.94, 0.27, 0.27]), 2: np.array([0.96, 0.62, 0.04]), 3: np.array([0.55, 0.36, 0.96])}
    for cid, col in palette.items():
        m = pred_sem == cid
        overlay[m] = 0.30 * overlay[m] + 0.70 * col

    axes[2].imshow(np.clip(overlay, 0, 1))
    axes[2].contour(chip.sector_mask, levels=[0.5], colors=["#22d3ee"], linewidths=1.6)
    axes[2].contour(chip.sector_mask + chip.buffer_mask, levels=[0.5], colors=["#94a3b8"], linewidths=0.9, linestyles="--")
    axes[2].set_title("Mudança 2.5 m (Ciano=Setor SGB)", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    im_slp = axes[3].imshow(chip.dem_slope_deg, cmap="inferno", vmin=0, vmax=45)
    axes[3].set_title("Declividade DEM (°)", fontsize=10, fontweight="bold")
    axes[3].axis("off")
    fig.colorbar(im_slp, ax=axes[3], fraction=0.046, pad=0.04)
    return fig


def build_folium_map(sectors_gdf, change_gdfs, results) -> folium.Map:
    center = sectors_gdf.geometry.union_all().centroid
    fmap = folium.Map(location=[center.y, center.x], zoom_start=15, tiles="CartoDB dark_matter")
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Satellite",
        name="Satélite (Referência Visual)",
        overlay=False,
    ).add_to(fmap)

    res_by_id = {r.sector_id: r for r in results}
    for _, row in sectors_gdf.iterrows():
        sid = row["sector_id"]
        r = res_by_id.get(sid)
        score = r.iapv_score if r else 0.0
        border = "#ef4444" if score >= 65 else ("#f59e0b" if score >= 40 else "#22d3ee")
        tooltip = (
            f"<b>Setor:</b> {sid}<br>"
            f"<b>Grau SGB:</b> {row['risk_level']} ({row['grau_risco']})<br>"
            f"<b>Última Vistoria:</b> {row['survey_date']} ({row['staleness_years']} anos)<br>"
            f"<b>IAPV:</b> {score:.1f} — {r.triage_tier if r else ''}"
        )
        folium.GeoJson(
            row.geometry.__geo_interface__,
            name=f"Setor SGB {sid}",
            style_function=lambda _, c=border: {"color": c, "weight": 3, "fillColor": c, "fillOpacity": 0.14},
            tooltip=folium.Tooltip(tooltip),
        ).add_to(fmap)

    for cgdf in change_gdfs:
        for _, crow in cgdf.iterrows():
            col = CLASS_COLORS_HEX.get(int(crow["change_class_id"]), "#ef4444")
            folium.GeoJson(
                crow.geometry.__geo_interface__,
                name="Mudanças Detectadas (2.5 m)",
                style_function=lambda _, c=col: {"color": c, "weight": 1.5, "fillColor": c, "fillOpacity": 0.65},
                tooltip=f"{crow['change_class']} ({crow['area_m2']:.0f} m²)",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


def main() -> None:
    st.title("🛰️ VigIA-Risco — Monitoramento Satelital Pós-Vistoria em Áreas de Risco (SGB/CPRM)")
    st.caption(
        "Fusão Multi-Resolução (`CBERS-4A WPM 2 m` + `Sentinel-2 10 m` + `Sentinel-1 RTC SAR` + `DEM`) "
        "para priorização operacional de vistorias da Defesa Civil."
    )

    with st.sidebar:
        st.header("Parâmetros da Auditoria")
        mode = st.radio(
            "Fonte de Dados",
            ["Demo Instantânea (4 Regiões BR)", "Consulta Ao Vivo (SGB REST + STAC INPE/AWS)"],
            index=0,
        )
        offline_demo = mode.startswith("Demo")

        uf = st.selectbox("Estado (UF)", BRAZIL_UFS, index=0)
        municipio = None
        if not offline_demo:
            cities = cached_list_cities(uf)
            city_names = [f"{c['municipio']} ({c['num_sectors']} setores)" for c in cities]
            if city_names:
                chosen = st.selectbox("Município Mapeado pelo SGB", city_names)
                municipio = chosen.split(" (")[0]
            else:
                municipio = st.text_input("Município", value="Jaboatão dos Guararapes")

        t1_win = st.text_input("Janela Baseline (T1)", value="2023-07-01/2023-11-30")
        t2_win = st.text_input("Janela Recente (T2)", value="2026-07-01/2026-11-30")
        max_sec = st.slider("Máximo de Setores por Execução", min_value=1, max_value=10, value=4)
        onnx_path_str = st.text_input("Modelo ONNX (opcional, vazio = ensemble físico)", value="")
        run_btn = st.button("Executar Triagem IAPV", type="primary", use_container_width=True)

    if run_btn or "audit_state" not in st.session_state:
        onnx_p = Path(onnx_path_str) if onnx_path_str.strip() and Path(onnx_path_str).exists() else None
        with st.spinner("Consultando polígonos SGB e processando janelas multi-sensor..."):
            st.session_state["audit_state"] = run_municipal_audit(
                uf="" if offline_demo else uf,
                municipio=municipio,
                t1_window=t1_win,
                t2_window=t2_win,
                max_sectors=max_sec,
                onnx_model_path=onnx_p,
                out_dir="outputs/streamlit_audit",
                offline_demo=offline_demo,
            )

    state = st.session_state["audit_state"]
    results = state["results"]
    df = pd.DataFrame([asdict(r) for r in results])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Setores SGB Auditados", len(results))
    k2.metric(" Prioridade Crítica / Alta", int(sum(r.iapv_score >= 40.0 for r in results)))
    k3.metric("Nova Área Construída (+Edif.)", f"{sum(r.new_built_m2 for r in results):,.0f} m²")
    k4.metric("Cortes de Talude / Supressão", f"{sum(r.upslope_cut_m2 for r in results):,.0f} m²")

    col_map, col_tbl = st.columns([1.15, 1.0])
    with col_map:
        st.subheader("Mapa de Setores R3/R4 & Polígonos de Mudança (2.5 m)")
        fmap = build_folium_map(state["sectors_gdf"], state["change_gdfs"], results)
        st_folium(fmap, width=None, height=430, returned_objects=[])

    with col_tbl:
        st.subheader("Fila de Vistoria Ordenada por IAPV")
        display_cols = [
            "sector_id", "municipio", "risk_level", "survey_date",
            "new_built_m2", "upslope_cut_m2", "scar_m2", "iapv_score", "triage_tier",
        ]
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

        gpkg_bytes = Path(state["deliverables"]["gpkg"]).read_bytes()
        bulletin_txt = Path(state["deliverables"]["bulletin"]).read_text(encoding="utf-8")
        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Baixar GeoPackage (.gpkg QField)",
            data=gpkg_bytes,
            file_name="vigia_risco_auditoria_qfield.gpkg",
            mime="application/geopackage+sqlite3",
            use_container_width=True,
        )
        d2.download_button(
            "⬇️ Baixar Boletim Técnico (.md)",
            data=bulletin_txt,
            file_name="boletim_tecnico_defesa_civil.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.subheader("Inspeção Multi-Sensor por Setor (`T1` vs `T2` vs `Máscara 2.5 m` vs `Declividade`)")
    selected_sid = st.selectbox("Selecione o Setor para Inspeção Detalhada", [r.sector_id for r in results])
    chip, pred_sem = state["chips_cache"][selected_sid]
    fig = render_chip_figure(chip, pred_sem)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
