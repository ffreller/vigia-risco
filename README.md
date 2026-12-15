# VigIA-Risco

**Cross-Resolution & Terrain-Gated Satellite Change Detection for Brazil's Official Disaster Risk Zones (`SGB/CPRM`)**

`VigIA-Risco` bridges the multi-year monitoring gap between static geological field inspections (**18,936 official R3/R4 risk sectors** mapped by the *Serviço Geológico do Brasil* — SGB/CPRM) and rapid hillside/floodplain encroachment using **100% free Brazilian & open satellite imagery**:

- **CBERS-4A WPM (`2 m` panchromatic + `8 m` multispectral → `2.5 m` 4-band RGB+NIR)** via INPE's Brazil Data Cube STAC (`CB4A-WPM-L4-DN-1`)
- **Sentinel-2 L2A (`10 m`, 10 surface-reflectance bands + 4 physical indices)** via INPE BDC (`S2_L2A-1`, `S2-16D-2`) & AWS Earth Search (`sentinel-2-c1-l2a`)
- **Sentinel-1 RTC SAR (`10 m` terrain-corrected `Gamma0` + `layover_shadow_mask` + `local_incidence_angle`)** via INPE BDC (`sentinel-1-rtc-1`)
- **Copernicus GLO-30 / TOPODATA DEM (`Slope`, `Aspect`, `Topographic Wetness Index`)**

---

## Core Scientific & Operational Contributions

1. **`BR-RiscoCD` Multi-Region Benchmark:** Co-registered `1.28 km × 1.28 km` chips (`128×128` @ `10 m` and `512×512` @ `2.5 m` — exact `1:4` integer grid ratio) across four contrasting Brazilian disaster regimes (`Grande Recife-PE`, `Região Serrana-RJ`, `Grande SP & Litoral Norte-SP`, and `RMBH-MG`) with **Spatial Sub-Basin Blocking** and **Leave-One-Region-Out (`LORO`)** zero-shot evaluation.
2. **`VigIA-Net` Architecture (`< 19` Colab L4 Compute Units):**
   - **SIMA (Spectral-Index & Multispectral Adapter)** + **Rank-16 LoRA** on frozen `SAM 2.1 Hiera-Small`.
   - **TL-CMG (Terrain- & Layover-Aware Cross-Modal Gate)** suppressing C-band radar foreshortening/layover false alarms on steep escarpments while leveraging SAR through rainy-season clouds.
   - **CBERS-4A `2.5 m` Dual-Resolution Fusion & Privileged Edge Teacher** (via `Modality Dropout`), producing `2.5 m` sub-hectare change masks even on dates when only `10 m` Sentinel-2/1 passes exist.
3. **`IAPV` Operational Priority Index & Public Dashboard:** Converts pixel predictions (`+Edificação`, `+Corte / Solo Exposto`, `+Cicatriz / Alagamento`) and SGB survey metadata (`data_setor`, `grau_risco`, `num_pess`, `cobrade_01`) into ranked municipal inspection queues exported directly as **QGIS / QField GeoPackages (`.gpkg`)** and **Markdown/HTML Inspection Bulletins**.

---

## Quick Start

### 1. Local / CPU Installation
```bash
pip install -e ".[app,dev]"
pytest
```

### 2. Audit Any Brazilian Municipality via CLI
```bash
# List SGB-mapped municipalities in a state
vigia-risco list-cities --uf PE

# Run live windowed STAC + SGB audit and export QField GeoPackage + Bulletin
vigia-risco audit --uf PE --municipio "Recife" --max-sectors 5 --out-dir outputs/recife_audit
```

### 3. Launch the Interactive *Defesa Civil* Web Dashboard
```bash
streamlit run app/streamlit_app.py
```

### 4. Google Colab L4 Training Workflow (`~18.5` Compute Units Total)
1. **`notebooks/01_build_br_riscocd_cpu.ipynb`** — [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ffreller/vigia-risco/blob/main/notebooks/01_build_br_riscocd_cpu.ipynb) Run on **free CPU** (`0.0` GPU units) to fetch live SGB risk sectors + windowed INPE/AWS STAC COGs, apply Gram-Schmidt 2 m CBERS-4A pan-sharpening, generate Silver labels, and pack `.npz` tensors.
2. **`notebooks/02_train_vigianet_colab_l4.ipynb`** — [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ffreller/vigia-risco/blob/main/notebooks/02_train_vigianet_colab_l4.ipynb) Run on **Colab L4 (`24 GB`, `bf16`)** to train baselines (`SegFormer-B2`, `ViT-EO`), `VigIA-Net` ablations (`A1–A4`), and `4-fold LORO` experiments from local NVMe SSD.
3. **`notebooks/03_export_and_city_audit.ipynb`** — [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ffreller/vigia-risco/blob/main/notebooks/03_export_and_city_audit.ipynb) Calibrate probabilities, export quantized ONNX weights for zero-GPU Hugging Face Spaces deployment, and run municipal case studies.
