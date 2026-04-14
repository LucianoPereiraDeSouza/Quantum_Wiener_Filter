### Quantum Error Mitigation via Wiener Filtering: Derivações Matemáticas

#### 1) Base teórica dos documentos de referência
Dos documentos `DSP_QM_Isomorphism_Article.docx` e `OSD_Article_A_v4_corrected.docx`, usamos os pontos centrais:

- Canal quântico CPTP em forma de Kraus:
  \[
  \mathcal{E}(\rho) = \sum_k M_k\rho M_k^\dagger, \qquad \sum_k M_k^\dagger M_k = I.
  \]
- Isomorfismo Kraus–impulso (Theorem 1 do artigo DSP-QM): composição de canais corresponde a convolução discreta operator-valued.
- Interpretação de mitigação como **deconvolução**: recuperar sinal quântico pré-ruído quando o canal efetivo é conhecido/aproximado.

#### 2) Representação vetorizada (Liouville)
Usando vetorização coluna-major \(\mathrm{vec}(\cdot)\):
\[
\mathrm{vec}(\mathcal{E}(\rho)) = H\,\mathrm{vec}(\rho),
\]
onde
\[
H = \sum_k M_k \otimes M_k^*.
\]
Assim, a propagação de ruído é um sistema linear matricial.

#### 3) Problema de mitigação como estimação linear
Modelo:
\[
y = Hx + n,
\]
onde
- \(x = \mathrm{vec}(\rho_{\text{ideal}})\),
- \(y = \mathrm{vec}(\rho_{\text{noisy}})\),
- \(n\) agrega model mismatch + ruído estatístico.

Queremos estimador linear \(\hat x = Wy\) minimizando MSE.

#### 4) Filtro de Wiener matricial para canais quânticos
Assumindo covariâncias isotrópicas:
\[
R_{xx} = S_{xx}I, \qquad R_{nn} = S_{nn}I,
\]
o estimador LMMSE fornece:
\[
W = H^\dagger\left(HH^\dagger + \lambda I\right)^{-1},
\qquad
\lambda = \frac{S_{nn}}{S_{xx}}.
\]
No limite \(\lambda\to 0\), recupera pseudo-inversa regularizada.

No código (`wiener_filter.py`):
\[
W = H^\dagger\,\mathrm{pinv}(HH^\dagger + \lambda I).
\]

#### 5) Recuperação de estado e projeção física
Após aplicar \(W\):
\[
\hat\rho = \mathrm{mat}(W\,\mathrm{vec}(\rho_{\text{noisy}})).
\]
Como aproximações podem violar positividade, projetamos no conjunto de matrizes densidade:
1. hermitização,
2. corte de autovalores negativos,
3. renormalização por traço.

#### 6) Caso amplitude damping (C1)
Para um qubit:
\[
K_0 = \begin{bmatrix}1&0\\0&\sqrt{1-\gamma}\end{bmatrix},
\quad
K_1 = \begin{bmatrix}0&\sqrt{\gamma}\\0&0\end{bmatrix}.
\]
Canal:
\[
\mathcal{E}_{AD}(\rho)=K_0\rho K_0^\dagger + K_1\rho K_1^\dagger.
\]
Estimativa simples de \(\gamma\) por população excitada:
\[
\hat\gamma \approx 1 - \frac{p_1^{\text{out}}}{p_1^{\text{in}}}.
\]

#### 7) Relação com baselines
- **ZNE**: extrapolação polinomial para ruído zero em múltiplas escalas.
- **PEC**: inversão probabilística (quase-probabilidades) do canal.
- **CDR**: regressão entre observáveis ideais e ruidosos em circuitos de treino Clifford.

Todos comparados com o método Wiener sob mesmas seeds e cenários simulados.

#### 8) Hipótese de falha em ruído adversarial (C5)
Quando o ruído não é bem representado por operador linear estacionário único (ex.: regra state-dependent não-linear), a formulação deconvolutiva quebra e o filtro Wiener perde validade — esperado pelo desenho do controle negativo.
