# Ambiente da JACI. Uso, no terminal ou dentro de um job:  source jaci/env.sh
# Tudo fica em /p, porque os nós de computação não enxergam a HOME.
export PROBAV_BASE="${PROBAV_BASE:-/p/projetos/solarai/${PBS_O_LOGNAME:-$USER}}"
export PROBAV_DATA_ROOT="$PROBAV_BASE/data/probaV"      # arquivos diários L1d
export PROBAV_OUT="$PROBAV_BASE/results/probav_monthly" # arquivos mensais e mapas
export XDG_DATA_HOME="$PROBAV_BASE/cache"               # o cartopy guarda as linhas de costa em cache/cartopy
export MPLCONFIGDIR="$PROBAV_BASE/cache/matplotlib"
export PATH="$PROBAV_BASE/envs/precipitation_saa/bin:$PATH"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1         # o paralelismo é por mês
mkdir -p "$PROBAV_DATA_ROOT" "$PROBAV_OUT" "$XDG_DATA_HOME" "$MPLCONFIGDIR"
