#!/bin/bash

#SBATCH --mail-user=karola.schneider@campus.lmu.de
#SBATCH --mail-type=FAIL,END
#SBATCH --partition=Krater
#SBATCH --export=NONE
#SBATCH --cpus-per-task=8  

# Environment Variables
export WANDB_MODE="disabled"
export WANDB_SILENT="true"

# Initialize pyenv
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"

if command -v pyenv 1>/dev/null 2>&1; then
    eval "$(pyenv init --path)"
    eval "$(pyenv init -)"
    eval "$(pyenv virtualenv-init -)"
else
    echo "pyenv is not available. Exiting."
    exit 1
fi

# 1. Ensure Python 3.11.0 is available
if ! pyenv versions --bare | grep -q "^3.11.0$"; then
    echo "Installing Python 3.11.0..."
    pyenv install 3.11.0
fi
pyenv local 3.11.0

# 2. Check if the virtualenv exists before creating it
# This prevents the "already exists" error
if ! pyenv virtualenvs | grep -q "qrc-venv"; then
    echo "Creating virtual environment qrc-venv..."
    pyenv virtualenv 3.11.0 qrc-venv
else
    echo "Virtual environment qrc-venv already exists. Reusing it."
fi

# 3. Activate
# Note: In some shell environments, 'pyenv activate' needs the full path or shell re-init
pyenv activate qrc-venv || source "$(pyenv root)/versions/qrc-venv/bin/activate"

if [ -n "$SLURM_CPUS_PER_TASK" ]; then
    echo "Configuring parallelization for $SLURM_CPUS_PER_TASK CPUs..."
    export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
    export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
    export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
    export VECLIB_MAXIMUM_THREADS=$SLURM_CPUS_PER_TASK
    export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
fi

echo "Starting dependency check..."

# 4. Install requirements (pip is smart enough to skip if already installed)
pip install -r requirements.txt

echo "Dependencies verified. Starting main.py..."

# 5. Run
if [ -z "$SNAPSHOT_DIR" ]; then
    python -u src/main.py "$@"
else
    python -u "${SNAPSHOT_DIR}/main.py" "$@"
fi