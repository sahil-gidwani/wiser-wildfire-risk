# Loaded by every job: the Python module, then the project's virtual environment.
# If this module is missing, list the choices with `module spider Python` and set WISER_MODULES,
# e.g. export WISER_MODULES="GCCcore/12.3.0 Python/3.11.3"   (Python 3.11 or newer works).
module purge
module load ${WISER_MODULES:-GCCcore/13.3.0 Python/3.12.3}
if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
fi
export PYTHONUNBUFFERED=1
mkdir -p logs
