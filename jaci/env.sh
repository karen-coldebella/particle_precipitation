# Ambiente da JACI. Uso, no terminal ou dentro de um job:  source jaci/env.sh
# Tudo fica em /p, porque os nós de computação não enxergam a HOME.
export PROBAV_BASE="${PROBAV_BASE:-/p/projetos/solarai/${PBS_O_LOGNAME:-$USER}}"
export PROBAV_DATA_ROOT="$PROBAV_BASE/data/probaV"      # arquivos diários L1d
export PROBAV_OUT="$PROBAV_BASE/results/probav_monthly" # arquivos mensais e mapas
export LTIME_OUT="$PROBAV_BASE/results/proba_Lstar_L"   # gráficos de L x tempo
export PROBAV_TRATADO="$PROBAV_BASE/data/probaV_tratado"     # fluxo limpo, 1 valor por minuto
export LTIME_TRATADO="$PROBAV_BASE/results/proba_L_tratado"  # dados tratados com o L: tabelas e figuras
export QD_DIR="$PROBAV_BASE/data/QinDenton"             # Dst, Kp e parâmetros do T05
export LTIME_CACHE="$PROBAV_BASE/cache/lstar"           # L já calculado (permite retomar)
export SPACEPY="$PROBAV_BASE/cache"                     # configuração do spacepy
export XDG_DATA_HOME="$PROBAV_BASE/cache"               # o cartopy guarda as linhas de costa em cache/cartopy
export MPLCONFIGDIR="$PROBAV_BASE/cache/matplotlib"
export PATH="$PROBAV_BASE/envs/precipitation_saa/bin:$PATH"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1         # o paralelismo é por mês
mkdir -p "$LTIME_OUT" "$QD_DIR" "$LTIME_CACHE" "$PROBAV_DATA_ROOT" "$PROBAV_OUT" "$XDG_DATA_HOME" "$MPLCONFIGDIR"
cp -u "$(dirname "${BASH_SOURCE[0]}")/README_data.md" "$PROBAV_BASE/data/README.md"   # explica os dados
