---
title: VigIA-Risco
emoji: 🛰️
colorFrom: red
colorTo: yellow
sdk: streamlit
sdk_version: "1.38.0"
app_file: app/streamlit_app.py
pinned: false
license: mit
short_description: Monitoramento Satelital Pós-Vistoria em Áreas de Risco (SGB)
---

# VigIA-Risco — Triagem Satelital Pós-Vistoria para Defesa Civil

Ferramenta aberta de detecção de mudanças multi-sensor (**CBERS-4A WPM 2 m** + **Sentinel-2 10 m** + **Sentinel-1 RTC SAR** + **DEM**) integrada diretamente aos **18.936 setores oficiais de risco geológico e hidrológico R3/R4** do **Serviço Geológico do Brasil (SGB/CPRM)**.

## Como Implantar Gratuitamente no Hugging Face Spaces (2 vCPU / 16 GB RAM)
1. Crie um novo Space no Hugging Face (`SDK = Streamlit`, `Hardware = CPU basic — Free`).
2. Copie o conteúdo deste cabeçalho YAML para o `README.md` na raiz do Space.
3. Envie o repositório `vigia-risco` juntamente com o arquivo `outputs/vigia_net_int8.onnx` exportado pelo notebook `03_export_and_city_audit.ipynb`.
