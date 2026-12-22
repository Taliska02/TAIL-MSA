#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate dlf
cd /root/autodl-tmp/mmsa_univ
python univ_all.py
echo "UNIV_EXIT_CODE=$?"
