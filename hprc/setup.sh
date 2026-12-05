#!/bin/bash
# One-time setup on a Grace login node (the login nodes have internet; compute nodes may not).
# Run from the repository root, cloned under $SCRATCH (home is too small for the ~8 GB of data):
#   cd $SCRATCH && git clone -b experiments https://github.com/sahil-gidwani/wiser-wildfire-risk.git
#   cd wiser-wildfire-risk && bash hprc/setup.sh
set -euo pipefail
source hprc/env.sh

if [ ! -d .venv ]; then
    python -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt   # the default torch wheel brings its own CUDA libraries

# Download NDWS from Kaggle into data/ (about 4 GB, no login needed). The conversion runs as a job.
python -c "from wiser.data import download; print(len(download()), 'TFRecord files ready')"
python -c "import torch; print('torch', torch.__version__, '| CUDA build', torch.version.cuda)"
echo "Setup done. Next: bash hprc/submit_all.sh"
