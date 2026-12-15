"""Generate validated Jupyter v4 (.ipynb) Colab CPU & L4 GPU notebooks for VigIA-Risco."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def make_notebook(cells: list[nbf.NotebookNode], accelerator: str | None = None) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    colab_meta = {"provenance": []}
    if accelerator:
        colab_meta["accelerator"] = accelerator
        colab_meta["gpuType"] = "L4"
    nb["metadata"] = {
        "colab": colab_meta,
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


def build_01_cpu_data_notebook() -> Path:
    cells = [
        nbf.v4.new_markdown_cell(
            "# 01 — Build `BR-RiscoCD` Multi-Sensor Chips on Free CPU (`0.0` GPU Units)\n\n"
            "**Runtime:** Standard Google Colab **CPU** (`Runtime -> Change runtime type -> None`) or local workstation.\n\n"
            "This notebook:\n"
            "1. Queries official **SGB/CPRM R3/R4 risk sectors** across `PE`, `RJ`, `SP`, and `MG` (`geoportal.sgb.gov.br`).\n"
            "2. Streams **only intersecting `1.28 km × 1.28 km` UTM windows** via HTTP byte-range reads from:\n"
            "   - **INPE Brazil Data Cube STAC** (`CB4A-WPM-L4-DN-1` 2 m Pan + 8 m BGR-NIR, `S2-16D-2`, `sentinel-1-rtc-1`),\n"
            "   - **AWS Earth Search STAC** (`sentinel-2-c1-l2a`, `cop-dem-glo-30`).\n"
            "3. Applies **Gram-Schmidt `2.5 m` 4-band pan-sharpening**, computes DEM terrain priors (`Slope`, `TWI`) and Silver pseudo-labels, "
            "and bundles everything into a single `.tar` archive on Google Drive for instant NVMe unpacking on L4."
        ),
        nbf.v4.new_code_cell(
            "# 1. Mount Google Drive & install VigIA-Risco\n"
            "import os\n"
            "from pathlib import Path\n\n"
            "IN_COLAB = 'COLAB_GPU' in os.environ or Path('/content').exists()\n"
            "if IN_COLAB:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    DRIVE_DIR = Path('/content/drive/MyDrive/vigia_risco')\n"
            "else:\n"
            "    DRIVE_DIR = Path('./outputs/drive_mirror')\n"
            "DRIVE_DIR.mkdir(parents=True, exist_ok=True)\n"
            "print('Target archive folder:', DRIVE_DIR)"
        ),
        nbf.v4.new_code_cell(
            "# Auto-clone and install vigia-risco when running inside Google Colab\n"
            "import subprocess, sys\n"
            "if IN_COLAB and not Path('/content/vigia-risco').exists():\n"
            "    subprocess.run(['git', 'clone', 'https://github.com/ffreller/vigia-risco.git', '/content/vigia-risco'], check=True)\n"
            "if IN_COLAB:\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', '/content/vigia-risco/requirements-colab.txt'], check=True)\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '-e', '/content/vigia-risco'], check=True)\n\n"
            "from vigia_risco.config import load_config\n"
            "from vigia_risco.data.sgb_client import SGBRiskClient, build_sector_grid_and_masks\n"
            "from vigia_risco.data.stac_ingestor import WindowedSTACIngestor\n"
            "from vigia_risco.data.silver_labels import generate_silver_change_mask\n"
            "from vigia_risco.data.dataset import save_chip_npz\n\n"
            "cfg = load_config()\n"
            "sgb = SGBRiskClient()\n"
            "stac = WindowedSTACIngestor()"
        ),
        nbf.v4.new_code_cell(
            "# 2. Discover live SGB-mapped municipalities across our 4 benchmark states\n"
            "for uf in ['PE', 'RJ', 'SP', 'MG']:\n"
            "    top_cities = sgb.list_municipalities(uf)[:5]\n"
            "    print(f'{uf}:', top_cities)"
        ),
        nbf.v4.new_code_cell(
            "# 3. Extract multi-modal bi-temporal chips & pack single NVMe-ready tar archive\n"
            "import json, tarfile\n\n"
            "WORK_CHIPS = Path('/tmp/br_riscocd_build')\n"
            "WORK_CHIPS.mkdir(parents=True, exist_ok=True)\n"
            "manifest = []\n\n"
            "SECTORS_PER_REGION = 10  # Increase to 150+ for full Gold + 600+ for Silver benchmark\n"
            "T1_RANGE = '2022-06-01/2022-10-31'\n"
            "T2_RANGE = '2026-06-01/2026-11-30'\n\n"
            "for region_key, rcfg in cfg['regions'].items():\n"
            "    uf = rcfg['uf']\n"
            "    gdf = sgb.fetch_risk_sectors(uf=uf, max_records=SECTORS_PER_REGION)\n"
            "    print(f'Region {region_key}: fetched {len(gdf)} official SGB risk sectors')\n"
            "    for idx, row in gdf.iterrows():\n"
            "        sid = row['sector_id']\n"
            "        grid, smask, bmask, wgs_box = build_sector_grid_and_masks(row.geometry, sid)\n"
            "        try:\n"
            "            chip = stac.build_bitemporal_chip(\n"
            "                sector_id=sid, grid=grid, bbox_wgs84=wgs_box,\n"
            "                sector_mask=smask, buffer_mask=bmask,\n"
            "                t1_range=T1_RANGE, t2_range=T2_RANGE,\n"
            "            )\n"
            "            silver_lbl = generate_silver_change_mask(chip)\n"
            "            # Group into ~5 km spatial blocks using quantized UTM coordinates to prevent spatial leakage\n"
            "            basin_block = f\"{uf}_{int(grid.minx // 5000)}_{int(grid.miny // 5000)}\"\n"
            "            npz_path = save_chip_npz(WORK_CHIPS / f'{sid}.npz', chip, silver_lbl, region_key, basin_block)\n"
            "            manifest.append({'path': npz_path.name, 'region': region_key, 'sub_basin_id': basin_block})\n"
            "        except Exception as exc:\n"
            "            print(f'  Skipped {sid}: {exc}')\n\n"
            "(WORK_CHIPS / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')\n"
            "tar_out = DRIVE_DIR / 'br_riscocd_chips.tar'\n"
            "with tarfile.open(tar_out, 'w') as tf:\n"
            "    for p in WORK_CHIPS.iterdir():\n"
            "        tf.add(p, arcname=p.name)\n"
            "print(f'Packed {len(manifest)} multi-modal chips -> {tar_out}')"
        ),
    ]
    out = NB_DIR / "01_build_br_riscocd_cpu.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(make_notebook(cells, accelerator=None), out)
    return out


def build_02_l4_train_notebook() -> Path:
    cells = [
        nbf.v4.new_markdown_cell(
            "# 02 — Train `VigIA-Net`, Ablations (`A1–A4`) & 4-Fold `LORO` on Colab L4 (`~15` Units)\n\n"
            "**Runtime:** Google Colab **NVIDIA L4 GPU (`24 GB VRAM`)** with `bf16` mixed precision.\n\n"
            "> **Compute-Saving Rule:** This notebook copies `br_riscocd_chips.tar` from Google Drive to `/content/br_riscocd/` "
            "on local NVMe SSD (`< 30 s`) so `DataLoader` workers never stall on Drive FUSE I/O."
        ),
        nbf.v4.new_code_cell(
            "import json, os, subprocess, sys, tarfile\n"
            "from pathlib import Path\n"
            "import torch\n\n"
            "assert torch.cuda.is_available(), 'Select Runtime -> Change runtime type -> L4 GPU!'\n"
            "print('GPU:', torch.cuda.get_device_name(0), '| bf16 supported:', torch.cuda.is_bf16_supported())\n"
            "torch.backends.cuda.matmul.allow_tf32 = True\n"
            "torch.backends.cudnn.allow_tf32 = True\n\n"
            "if Path('/content').exists():\n"
            "    if not Path('/content/vigia-risco').exists():\n"
            "        subprocess.run(['git', 'clone', 'https://github.com/ffreller/vigia-risco.git', '/content/vigia-risco'], check=True)\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', '/content/vigia-risco/requirements-colab.txt'], check=True)\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '-e', '/content/vigia-risco'], check=True)"
        ),
        nbf.v4.new_code_cell(
            "# Unpack pre-built float16 .npz chips directly onto fast local NVMe SSD\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n\n"
            "DRIVE_DIR = Path('/content/drive/MyDrive/vigia_risco')\n"
            "LOCAL_DATA = Path('/content/br_riscocd')\n"
            "LOCAL_DATA.mkdir(parents=True, exist_ok=True)\n\n"
            "with tarfile.open(DRIVE_DIR / 'br_riscocd_chips.tar', 'r') as tf:\n"
            "    tf.extractall(LOCAL_DATA)\n\n"
            "manifest = json.loads((LOCAL_DATA / 'manifest.json').read_text())\n"
            "for item in manifest:\n"
            "    item['path'] = str(LOCAL_DATA / Path(item['path']).name)\n"
            "print(f'Unpacked {len(manifest)} chips to local NVMe: {LOCAL_DATA}')"
        ),
        nbf.v4.new_code_cell(
            "# Run Ablation Suite (B1, B2, A1..A4) on Leak-Free Spatial Block Split\n"
            "import pandas as pd\n"
            "import yaml\n"
            "from torch.utils.data import DataLoader\n"
            "from vigia_risco.config import ABLATIONS_CONFIG_PATH\n"
            "from vigia_risco.data.dataset import BRRiscoCDDataset, create_spatial_block_splits, create_loro_splits\n"
            "from vigia_risco.models.baselines import build_experiment_model\n"
            "from vigia_risco.models.lora import count_parameters\n"
            "from vigia_risco.trainer import VigIATrainer\n\n"
            "exp_suite = yaml.safe_load(ABLATIONS_CONFIG_PATH.read_text())\n"
            "splits = create_spatial_block_splits(manifest, train_ratio=0.70, val_ratio=0.15)\n\n"
            "train_ds = BRRiscoCDDataset(splits['train'], is_train=True)\n"
            "val_ds = BRRiscoCDDataset(splits['val'], is_train=False)\n"
            "test_ds = BRRiscoCDDataset(splits['test'], is_train=False)\n\n"
            "train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=2, pin_memory=True)\n"
            "val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)\n"
            "test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)\n\n"
            "EPOCHS = 35\n"
            "ablation_rows = []\n"
            "for exp_id, ecfg in exp_suite['experiments'].items():\n"
            "    if ecfg['type'] == 'spectral_rf':\n"
            "        continue\n"
            "    print(f'\\n=== Training {exp_id}: {ecfg[\"description\"]} ===')\n"
            "    model = build_experiment_model(ecfg, pretrained=True)\n"
            "    pstats = count_parameters(model)\n"
            "    ckpt_path = DRIVE_DIR / 'checkpoints' / f'{exp_id}_best.pt'\n"
            "    trainer = VigIATrainer(model, lr=3e-4, backbone_lora_lr=1.5e-4, grad_accum_steps=2, use_bf16=True)\n"
            "    trainer.fit(train_loader, val_loader=val_loader, epochs=EPOCHS, checkpoint_path=ckpt_path)\n"
            "    test_metrics = trainer.evaluate(test_loader)\n"
            "    ablation_rows.append({'experiment': exp_id, 'trainable_M': round(pstats['trainable']/1e6, 2), **test_metrics})\n\n"
            "df_ablation = pd.DataFrame(ablation_rows)\n"
            "df_ablation.to_csv(DRIVE_DIR / 'ablation_results.csv', index=False)\n"
            "display(df_ablation)"
        ),
        nbf.v4.new_code_cell(
            "# 4-Fold Leave-One-Region-Out (LORO) Cross-Biome Zero-Shot Generalization\n"
            "loro_rows = []\n"
            "full_cfg = exp_suite['experiments']['A4_vigia_net_full']\n"
            "for fold_name, fcfg in exp_suite['loro_folds'].items():\n"
            "    held_out = fcfg['test_region']\n"
            "    lsplits = create_loro_splits(manifest, held_out_region=held_out)\n"
            "    if not lsplits['test']:\n"
            "        continue\n"
            "    print(f'\\n=== LORO Fold {fold_name} (Zero-Shot Held-Out Region: {held_out}) ===')\n"
            "    tr_ld = DataLoader(BRRiscoCDDataset(lsplits['train'], is_train=True), batch_size=8, shuffle=True, num_workers=2)\n"
            "    va_ld = DataLoader(BRRiscoCDDataset(lsplits['val'], is_train=False), batch_size=8, shuffle=False, num_workers=2)\n"
            "    te_ld = DataLoader(BRRiscoCDDataset(lsplits['test'], is_train=False), batch_size=8, shuffle=False, num_workers=2)\n"
            "    model = build_experiment_model(full_cfg, pretrained=True)\n"
            "    trainer = VigIATrainer(model, grad_accum_steps=2, use_bf16=True)\n"
            "    trainer.fit(tr_ld, val_loader=va_ld, epochs=30, checkpoint_path=DRIVE_DIR / 'checkpoints' / f'loro_{held_out}.pt')\n"
            "    res = trainer.evaluate(te_ld)\n"
            "    loro_rows.append({'held_out_region': held_out, **res})\n\n"
            "df_loro = pd.DataFrame(loro_rows)\n"
            "df_loro.to_csv(DRIVE_DIR / 'loro_cross_region_results.csv', index=False)\n"
            "display(df_loro)"
        ),
    ]
    out = NB_DIR / "02_train_vigianet_colab_l4.ipynb"
    nbf.write(make_notebook(cells, accelerator="GPU"), out)
    return out


def build_03_export_and_audit_notebook() -> Path:
    cells = [
        nbf.v4.new_markdown_cell(
            "# 03 — Zero-Overhead LoRA Merge, Quantized ONNX Export & 4-Region Municipal Audit\n\n"
            "Exports the trained `VigIA-Net` checkpoint to **ONNX (`fp32` + dynamic `int8`)** for zero-GPU Hugging Face Spaces "
            "deployment, then runs municipal risk-sector audits exporting **QField GeoPackages (`.gpkg`)** and **Technical Triage Bulletins**."
        ),
        nbf.v4.new_code_cell(
            "import subprocess, sys\n"
            "from pathlib import Path\n"
            "if Path('/content').exists():\n"
            "    if not Path('/content/vigia-risco').exists():\n"
            "        subprocess.run(['git', 'clone', 'https://github.com/ffreller/vigia-risco.git', '/content/vigia-risco'], check=True)\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', '/content/vigia-risco/requirements-colab.txt'], check=True)\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '-e', '/content/vigia-risco'], check=True)\n\n"
            "import torch\n"
            "from vigia_risco.models.vigia_net import VigIANet\n"
            "from vigia_risco.export.onnx_runner import export_vigia_to_onnx\n"
            "from vigia_risco.cli import run_municipal_audit\n\n"
            "CKPT_PATH = Path('/content/drive/MyDrive/vigia_risco/checkpoints/A4_vigia_net_full_best.pt')\n"
            "OUT_ONNX = Path('outputs/vigia_net.onnx')\n\n"
            "model = VigIANet(pretrained_backbone=False)\n"
            "if CKPT_PATH.exists():\n"
            "    ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)\n"
            "    model.load_state_dict(ckpt['state_dict'], strict=False)\n"
            "    print('Loaded trained L4 checkpoint:', CKPT_PATH)\n\n"
            "onnx_path = export_vigia_to_onnx(model, OUT_ONNX, quantize_int8=True)\n"
            "print('Exported zero-GPU ONNX Runtime model ->', onnx_path)"
        ),
        nbf.v4.new_code_cell(
            "# Run live municipal SGB + STAC audit for Jaboatão dos Guararapes (PE) and export QField GeoPackage\n"
            "audit = run_municipal_audit(\n"
            "    uf='PE',\n"
            "    municipio='Jaboatão dos Guararapes',\n"
            "    t1_window='2023-08-01/2023-12-31',\n"
            "    t2_window='2026-08-01/2026-12-10',\n"
            "    max_sectors=4,\n"
            "    onnx_model_path=onnx_path,\n"
            "    out_dir='outputs/jaboatao_pe_audit',\n"
            ")\n"
            "print(Path(audit['deliverables']['bulletin']).read_text())"
        ),
    ]
    out = NB_DIR / "03_export_and_city_audit.ipynb"
    nbf.write(make_notebook(cells, accelerator=None), out)
    return out


if __name__ == "__main__":
    p1 = build_01_cpu_data_notebook()
    p2 = build_02_l4_train_notebook()
    p3 = build_03_export_and_audit_notebook()
    print("Generated notebooks:", p1, p2, p3)
