# Routed CLV Mathematical Framework

## Motivation

The framework no longer treats BG/NBD + Gamma-Gamma as the universal default. It is one route inside a broader assumption-aware analysis. A dataset is first diagnosed, then routed to the analysis method whose assumptions are the least violated.

The target remains customer-level horizon value:

\[
\operatorname{CLV}_i(H)=\mathbb{E}[N_i(H)]\,\mathbb{E}[M_i(H)\mid N_i(H)>0],
\]

where \(N_i(H)\) is the number of future orders by customer \(i\) in horizon \(H\), and \(M_i(H)\) is the average or total future monetary value depending on the route.

## Dataset diagnostics

For each dataset we estimate four groups of diagnostics from normalized transactions \((c_j,t_j,a_j)\):

1. Repeat signal:

\[
S_{repeat}=\frac{1}{n}\sum_i \mathbb{1}(F_i\ge 2),\quad
S_{holdout}=\frac{1}{n}\sum_i \mathbb{1}(N_i^{holdout}>0).
\]

2. Origin reliability:

\[
S_{strict}=\frac{1}{n}\sum_i \mathbb{1}(q_i\in Q_{eligible}\land \neg L_i),
\]

where \(q_i\) is origin quality and \(L_i\) marks possible left-censoring.

3. Monetary tail risk:

\[
R_{tail}=\frac{P99(\bar a_i)}{P50(\bar a_i)},\quad
C_{top1}=\frac{\sum_{i\in Top1\%} M_i}{\sum_i M_i}.
\]

4. Order granularity risk: whether the data has a clear order identifier or only a customer-time proxy.

These diagnostics produce route flags: standard repeat-purchase CLV, robust monetary CLV, sparse-repeat CLV, high left-censoring CLV, and order-proxy data.

## Route A: Standard repeat-purchase CLV

Use this only when repeat signal and origin reliability are acceptable.

For customer \(i\), BG/NBD models future purchase count:

\[
\mathbb{E}[N_i(H)] = f_{BG/NBD}(x_i,t_{x,i},T_i,H;r,\alpha,a,b).
\]

Gamma-Gamma models expected average transaction value:

\[
\mathbb{E}[\bar M_i]=g_{GG}(x_i,\bar m_i;p,q,\gamma).
\]

The prediction is:

\[
\widehat{CLV}_i(H)=\widehat{N}_i(H)\widehat{\bar M}_i.
\]

This route should be interpreted as the main CLV model only for datasets where the diagnostics support repeat-purchase assumptions.

## Route B: Robust monetary CLV

Use this when repeat modelling is plausible but monetary values are heavy-tailed.

A winsorized monetary variable is used for model fitting:

\[
\tilde m_i=\min(m_i, Q_\tau(m)),\quad \tau\in\{0.99,0.995\}.
\]

BG/NBD remains unchanged, while Gamma-Gamma is fitted on \(\tilde m_i\). This route reports both the raw revenue evaluation and the robust monetary source so that the effect of clipping is explicit.

## Route C: Sparse-repeat hurdle CLV

Use this when repeat signal is weak or holdout activity is very low. The problem is decomposed into three parts:

\[
\mathbb{E}[N_i(H)] = P_i(repeat)\,\mathbb{E}[N_i(H)\mid repeat],
\]

\[
\mathbb{E}[R_i(H)] = P_i(repeat)\,\mathbb{E}[R_i(H)\mid repeat].
\]

A supervised hurdle model is trained using an internal validation window inside the calibration period. Let \(z_i\) be RFM/RFMC features measured before the internal cutoff and \(y_i=\mathbb{1}(N_i^{val}>0)\). Then:

\[
\hat p_i = \sigma(\beta^\top z_i),
\]

\[
\widehat{\log(1+N_i^{val})}=\theta_N^\top z_i,
\quad
\widehat{\log(1+R_i^{val})}=\theta_R^\top z_i,
\]

fitted on repeat-positive internal validation customers for the conditional regressions. Final predictions on the outer calibration base are:

\[
\widehat{N}_i(H)=\hat p_i\max(1,\exp(\theta_N^\top z_i)-1),
\]

\[
\widehat{R}_i(H)=\hat p_i\max(0,\exp(\theta_R^\top z_i)-1).
\]

This route prioritizes repeat classification, PR-AUC, ranking, and top-k capture over MAE.

## Route D: High left-censoring / legacy fallback

Use this when many customers are possible legacy customers. Strict-origin customers remain eligible for BG/NBD. Origin-ineligible customers use empirical fallback:

\[
\hat \lambda_i = w_i\frac{F_i}{T_i} + (1-w_i)\lambda_{layer},
\quad
w_i=\frac{T_i}{T_i+d_0},
\]

\[
\widehat{N}_i(H)=H\hat\lambda_i.
\]

AOV is similarly shrunk toward the layer/global historical average. Full-population and strict-origin metrics are reported separately.

## Route E: Order-proxy analysis

If orders are approximated by customer-time or line aggregation, the model may still run, but results should be marked as proxy-based evidence. This route is not a separate model; it is a warning that affects interpretation.

## Baselines

Every routed model is compared to simple baselines:

1. Zero baseline:

\[
\widehat{N}_i(H)=0,\quad \widehat{R}_i(H)=0.
\]

2. Global historical average:

\[
\widehat{N}_i(H)=H\frac{\sum_i F_i}{\sum_i T_i},\quad
\widehat{\bar M}=\frac{\sum_i M_i}{\sum_i F_i}.
\]

3. Customer historical average with shrinkage:

\[
\hat \lambda_i = \frac{F_i+d_0\lambda_g}{T_i+d_0},
\quad
\hat m_i = \frac{F_i\bar m_i+k_0m_g}{F_i+k_0}.
\]

The routed framework is useful only when it either outperforms these baselines on the relevant metric or explains why a dataset should not be used as main CLV evidence.
