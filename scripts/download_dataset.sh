#!/bin/bash
# Script to download and prepare benchmark datasets for AnomalyAudioNet
# This script provides placeholders/links for publicly available datasets used in the paper.

DATA_DIR="data/raw"
mkdir -p $DATA_DIR

echo "==========================================="
echo "AnomalyAudioNet Dataset Downloader"
echo "==========================================="

# 1. UrbanSound8K
echo "Downloading UrbanSound8K..."
# wget https://goo.gl/8hY5ER -O $DATA_DIR/UrbanSound8K.tar.gz
# tar -xzf $DATA_DIR/UrbanSound8K.tar.gz -C $DATA_DIR/
echo "Placeholder: Please download UrbanSound8K manually from https://urbansounddataset.weebly.com/urbansound8k.html"

# 2. ESC-50
echo "Downloading ESC-50..."
# git clone https://github.com/karolpiczak/ESC-50.git $DATA_DIR/ESC-50
echo "Placeholder: ESC-50 can be downloaded from https://github.com/karolpiczak/ESC-50"

# 3. FSD50K
echo "Downloading FSD50K..."
echo "Placeholder: FSD50K can be downloaded via Zenodo (https://zenodo.org/record/4060432)"

# 4. DCASE 2020 Task 1A
echo "Downloading DCASE 2020 Task 1A..."
echo "Placeholder: Download from https://zenodo.org/record/3819968"

# 5. VGGSound
echo "Downloading VGGSound..."
echo "Placeholder: See instructions at https://github.com/hche11/VGGSound"

# 6. MIMII
echo "Downloading MIMII..."
echo "Placeholder: Download from https://zenodo.org/record/3384388"

# 7. MAD (AudioSet-Military)
echo "Downloading AudioSet-Military..."
echo "Placeholder: The MAD subset requires querying AudioSet ontology for military classes (gunfire, explosion, etc.) and downloading via youtube-dl/yt-dlp."

echo "==========================================="
echo "Download Phase Complete."
echo "Please run utils/preprocessing.py next to formalize the data."
echo "==========================================="
