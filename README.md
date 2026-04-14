### Quantum Error Mitigation via Wiener Filtering

#### Título do estudo
**Quantum Error Mitigation via Wiener Filtering: A Deconvolution Approach to NISQ Channel Recovery**

#### Visão geral
Este repositório implementa um framework completo de mitigação de erro quântico inspirado no isomorfismo DSP-QM (Kraus ↔ impulso discreto), tratando recuperação de canal como problema de **deconvolução**.

Componentes principais:
- `wiener_filter.py`: formulação matricial do filtro de Wiener em espaço de superoperadores.
- `baseline_methods.py`: ZNE, PEC e CDR em implementação reproduzível com Qiskit/Aer.
- `experiments.py`: execução dos cenários C1–C5 com 30 seeds e análise estatística.

#### Fundamentos teóricos utilizados
1. Canal quântico CPTP em representação de Kraus.
2. Composição de canais como convolução operator-valued (Theorem 1 do artigo DSP-QM).
3. Mitigação como deconvolução regularizada (Wiener/LMMSE) no espaço Liouville.

Mais detalhes em `mathematical_derivations.md`.

#### Estrutura de diretórios
- `results/`
  - `C1_GHZ_AmplitudeDamping.csv`
  - `C2_VQE_H2_ThermalRelaxation.csv`
  - `C3_RandomClifford_Depolarizing.csv`
  - `C4_QAOA_MaxCut_Crosstalk.csv`
  - `C5_AdversarialNoise_Control.csv`
  - `all_results.csv`
- `plots/`
  - gráficos por cenário (boxplot de |ΔO| e barras de fidelidade)
- `summary_statistics.csv`
- `mathematical_derivations.md`

#### Cenários experimentais
- **C1:** GHZ + amplitude damping
- **C2:** VQE(H₂) + thermal relaxation
- **C3:** Random Clifford + depolarizing
- **C4:** QAOA(MaxCut) + crosstalk
- **C5:** ruído adversarial (controle negativo)

Cada cenário usa 30 seeds fixas e calcula:
- erro absoluto de observável \(|\Delta O|\)
- fidelidade de estado
- overhead de shots

Também são aplicados testes de Wilcoxon (Wiener vs baselines).

#### Como executar
```bash
cd /home/ubuntu/quantum_wiener_filter
python3 -m pip install -U qiskit qiskit-aer numpy scipy pandas matplotlib
python3 experiments.py
```

#### Reprodutibilidade
- Seed global fixa: `GLOBAL_SEED = 1234`
- Número de seeds por cenário: `N_SEEDS = 30`
- Simulação 100% em Qiskit Aer (sem hardware real)
- Todas as saídas são regeneradas deterministicamente (dados e gráficos)

#### Notas metodológicas
- O método Wiener é implementado com regularização explícita \(\lambda = S_{nn}/S_{xx}\).
- C5 foi propositalmente construído como controle negativo (ruído state-dependent não-linear), em que a hipótese de convolução/inversão linear falha.
- As implementações baseline seguem forma padronizada para comparação direta, priorizando consistência experimental.

#### Arquivos principais
- `wiener_filter.py`
- `baseline_methods.py`
- `experiments.py`
- `mathematical_derivations.md`
