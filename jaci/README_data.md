# Dados do PROBA-V/EPT

| Pasta | O que é | Pode editar? |
|---|---|---|
| `probaV/` | **Dados originais**, como vieram da ESA: uma medida a cada 2 s | Não |
| `probaV_tratado/` | **Dados tratados**: limpos, com um valor de fluxo por minuto | Não, são refeitos pelo script |
| `QinDenton/` | Dst, Kp e parâmetros do vento solar usados pelo modelo de campo magnético T05 | Não |

Os dados tratados **com o L calculado** e as figuras ficam em `../results/proba_L_tratado/`.

Este arquivo vem do repositório (`jaci/README_data.md`) e é copiado para cá pelo `jaci/env.sh`. Para mudar o
texto, edite lá, porque uma mudança feita aqui pode ser substituída.

## 1. Dados originais: `probaV/`

- **Instrumento:** Energetic Particle Telescope (EPT), no satélite PROBA-V, a cerca de 820 km de altitude.
- **Produto:** L1d, da UCLouvain/CSR, baixado do portal ESA Space Weather com `scripts/probav_download.py`.
- **Período baixado:** 2013-06-01 a 2019-12-31.
- **Arquivos:** um por dia, `probaVAAAA/probaVAAAAMM/PROBAV_EPT_AAAAMMDD_L1d.dat.gz` (texto compactado).
- **Conteúdo:** fluxo de elétrons, prótons e hélio, qualidade do ajuste (`Chi2`), posição, campo magnético e L. O
  cabeçalho de cada arquivo descreve as colunas.

**Dias que não existem no site (84):** 2013-07-08; 2014-06-28 a 2014-09-14; 2017-04-20; 2017-04-21; 2018-09-17;
2018-12-13.

## 2. Dados tratados: `probaV_tratado/`

- **Arquivos:** um por mês, `probav_ept_1min_INICIO_FIM.csv`. O dia final não está incluído:
  `probav_ept_1min_20150301_20150401.csv` tem março de 2015 inteiro.
- **Gerados por:** `scripts/proba_Lstar_L.py`, no job `jaci/proba_L_time.pbs`.

### Como foi feito o tratamento

1. **Qualidade do ajuste.** Foram descartadas as medidas com `e-Chi2` maior ou igual a 2, limite recomendado pela
   equipe do EPT [1].
2. **Medidas filtradas.** Foram descartados os fluxos negativos, que no arquivo original marcam medidas retiradas pela
   equipe do EPT. O zero foi mantido, porque é uma medida válida: nenhuma partícula contada.
3. **Um valor por minuto.** O fluxo é a mediana de todas as medidas boas do minuto (até 30), incluindo os zeros. São
   necessárias pelo menos 5 medidas boas. A posição é a média do minuto.
4. **Limite de detecção.** Cada canal tem um fluxo mínimo, que se repete milhares de vezes nos dados e foi interpretado
   como o de uma única partícula contada. Se a mediana do minuto é igual ou menor que esse limite, o fluxo fica vazio e
   a coluna `below_...` recebe `True`.

| Canal (keV) | 500-600 | 600-700 | 700-800 | 800-1000 | 1000-2400 | 2400-8000 |
|---|---|---|---|---|---|---|
| Limite, em 1/(cm² s sr MeV) | 165 | 113 | 124 | 104 | 1,51 | 0,39 |

**Por que incluir os zeros na mediana?** Os dados têm picos isolados, de uma única medida, com fluxos de até ~10⁷
cercados de zeros. Se os valores baixos saem antes da mediana, só o pico sobra e o minuto parece ter um fluxo enorme.

### Colunas

| Coluna | Significado |
|---|---|
| `time` | Centro do minuto, em UTC |
| `flux_500_600keV` ... | Fluxo de elétrons do canal, em 1/(cm² s sr MeV) |
| `below_500_600keV` ... | `True` = medido, mas no limite de detecção ou abaixo |
| `pitch_deg` | Ângulo de passo local da medida, de 0 a 90 graus |
| `lat`, `lon` | Posição geográfica, em graus |
| `rad_Re` | Distância ao centro da Terra, em raios terrestres |
| `L_file` | L que vem no arquivo original (coluna `LI`) |
| `n_samples`, `n_good` | Medidas no minuto, e quantas passaram na limpeza no canal de 500-600 keV |

**Como ler um fluxo vazio:**

| `flux_...` | `below_...` | Significa |
|---|---|---|
| vazio | `True` | O satélite mediu, mas havia pouco ou nenhum fluxo |
| vazio | `False` | Não há medidas boas suficientes |

Não trate os vazios como zero nem os ignore ao calcular médias: descartar os minutos `below` faz a média subir.

## 3. Dados tratados com o L: `../results/proba_L_tratado/`

- `tabelas/`: as mesmas colunas, mais `L_m` (L de McIlwain), `L_star` (L* de Roederer) e `lm_lost` (`True` = partícula no
  cone de perda de *bounce*). O L foi calculado com o IRBEM, campo IGRF + T05, para ângulo de passo local de 90 graus. Ele
  fica vazio nas calotas polares (`L_file` > 10) e onde o IRBEM não encontra solução.
- `figuras/`: gráficos de L x tempo.
- `logs/`: registro de cada mês, com quantos minutos ficaram em cada situação.

A pasta `../results/proba_Lstar_L/` guarda a **versão antiga**, de antes deste tratamento (`e-Chi2` < 10 e zeros
descartados antes da mediana). Não use para resultados do cinturão interno.

## 4. Cuidados

- **Mudança no instrumento em 2014 [1].** Nominal de 2013-06-24 a 2014-06-27; calibração e testes de 2014-06-28 a
  2014-09-14; ajuste dos canais de elétrons abaixo de 1 MeV de 2014-09-15 a 2014-11-13; "recuperado" desde 2014-11-14.
  A equipe pede cuidado com os dados a partir de 2014-09-15. Evite comparar fluxos de antes e depois.
- **SAMA, em 1,3 < L < 1,8 [1].** Os elétrons podem ser afetados por *pile-up* (partículas que chegam quase juntas). O corte
  em `Chi2` não garante que isso foi eliminado.
- **Acima de 2400 keV em L < 2.** Quase tudo está no limite de detecção ou abaixo, e pode haver contaminação por prótons.
- **Europa.** Há uma falha de dados onde o satélite transmite para a estação de Redu [2].

## Referências

1. Borisov et al., ESWW 2019 (pôster):
   https://register-as.oma.be/esww16/contributions/public/S11-P1/S11-P1-05-BorisovStanislav/ESWW2019_EPTprod_v1.pdf
2. Pierrard et al. (2019), elétrons de MeV no cinturão interno com o PROBA-V/EPT: https://arxiv.org/abs/1903.12198
