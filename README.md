# Neutron-Star Equation of State and Speed of Sound: Synthetic Dataset

A single-file CUDA C++ program that generates random neutron-star equations of state (EoS), solves the Tolman–Oppenheimer–Volkoff (TOV) equations for each, and builds a machine-learning dataset of mass–radius (M–R) inputs and sound-speed targets.

The method follows Chatterjee, Sudhakaran and Mallick (2024), with the low-density tables from Hebeler *et al.* (2013). Choices the paper does not fix are listed in [Implementation choices](#implementation-choices).

> **This is synthetic data.** The EoSs are random sound-speed profiles and the M–R inputs are simulated using pulsar uncertainty windows. It is not a set of observations. Read [Known limitations](#known-limitations) first.

## Contents

- [Physical setup](#physical-setup)
- [Equation of state](#equation-of-state)
- [TOV equations](#tov-equations)
- [Numerical methods](#numerical-methods)
- [Dataset construction](#dataset-construction)
- [Validation](#validation)
- [Build and run](#build-and-run)
- [Known limitations](#known-limitations)
- [Implementation choices](#implementation-choices)
- [References](#references)

## Physical setup

The EoS is a relation $`P(\varepsilon)`$ between pressure $`P`$ and energy density $`\varepsilon`$. The squared speed of sound, in units of $`c^2`$, is

```math
c_s^2 = \left( \frac{\partial P}{\partial \varepsilon} \right)_s , \qquad 0 \le c_s^2 \le 1 .
```

The lower bound is thermodynamic stability and the upper bound is causality. The conformal limit at high density is $`c_s^2 \to 1/3`$.

| Quantity | Value |
|---|---|
| Saturation number density $`n_0`$ | $`0.16\ \mathrm{fm^{-3}}`$ |
| Saturation energy density $`\varepsilon_0`$ | $`148\ \mathrm{MeV\,fm^{-3}}`$ |

The quantities $`\varepsilon`$ and $`P`$ are kept in MeV fm⁻³. The TOV solver uses $`G = c = 1`$, radius in km and mass in solar masses, with two conversion factors:

```math
\kappa = \frac{G}{c^4} \times 1.602176634 \times 10^{32}\ \mathrm{J\,m^{-3}} \times 10^{6}\ \mathrm{m^2\,km^{-2}} \approx 1.3238 \times 10^{-6}\ \mathrm{km^{-2}}
```

per MeV fm⁻³, and

```math
L_\odot = \frac{G M_\odot}{c^2} \approx 1.4766\ \mathrm{km} .
```

## Equation of state

### Crust (BPS)

The crust uses Table 7 of Hebeler *et al.*, which extends to $`0.5\,n_0`$. The gap up to the first chiral effective theory (CET) entry at $`0.5792\,n_0`$ is interpolated. One row at $`\varepsilon \approx 0.939\ \mathrm{MeV\,fm^{-3}}`$ breaks monotonicity and is dropped.

### CET band

Each EoS takes the **soft** or **stiff** branch of Table 5, up to $`1.1\,n_0`$, with equal probability.

### Table interpolation

The crust and CET rows are interpolated with a monotone cubic Hermite (Fritsch–Carlson) spline in logarithmic variables $`x = \ln \varepsilon`$ and $`y = \ln P`$. The sound speed is the analytic derivative:

```math
c_s^2 = \frac{dP}{d\varepsilon} = \frac{P}{\varepsilon} \, \frac{dy}{dx}
```

### Quadratic overlap

Let $`\varepsilon_B = \varepsilon(1.1\,n_0)`$, which is 167.8 (soft) or 168.5 (stiff) MeV fm⁻³. On $`[\varepsilon_0, \varepsilon_B]`$ the pressure is quadratic:

```math
P(\varepsilon) = P_A + s_A (\varepsilon - \varepsilon_0) + q (\varepsilon - \varepsilon_0)^2 , \qquad q = \frac{s_B - s_A}{2 (\varepsilon_B - \varepsilon_0)}
```

Here $`P_A`$ and $`s_A`$ are the table pressure and sound speed at $`\varepsilon_0`$. Requiring $`P(\varepsilon_B) = P_B`$, the table pressure, gives the end slope:

```math
s_B = \frac{2 (P_B - P_A)}{\varepsilon_B - \varepsilon_0} - s_A
```

$`P`$ and $`c_s^2`$ are continuous at both ends. The table slope at $`\varepsilon_B`$ is not imposed; the program prints the mismatch.

### Random sound-speed region

The knots are at

```math
\varepsilon_k \in \lbrace \varepsilon_B,\ 2.5\,\varepsilon_0,\ 4\,\varepsilon_0,\ 5.5\,\varepsilon_0,\ 7\,\varepsilon_0,\ 8.5\,\varepsilon_0,\ 10\,\varepsilon_0,\ 25\,\varepsilon_0,\ 55\,\varepsilon_0,\ 90\,\varepsilon_0 \rbrace
```

The range $`[\varepsilon_0, 10\,\varepsilon_0]`$ is split into six equal segments of width $`1.5\,\varepsilon_0`$; the overlap occupies the start of the first one. The knot values are:

- at $`\varepsilon_B`$: $`s_B`$, for continuity
- at the next eight knots: uniform random, $`c_s^2 \sim U(10^{-6}, 1)`$
- at $`90\,\varepsilon_0`$: exactly $`1/3`$

Within a segment, let

```math
t = \frac{\varepsilon - \varepsilon_k}{\Delta_k} , \qquad \Delta_k = \varepsilon_{k+1} - \varepsilon_k
```

with end values $`a`$ and $`b`$. All segments except the last are linear:

```math
c_s^2 = a + (b - a) t
```

```math
P = P_k + \Delta_k \left( a t + \frac{b - a}{2} t^2 \right)
```

The last segment, from $`55\,\varepsilon_0`$ to $`90\,\varepsilon_0`$, is a smoothstep, so it reaches 1/3 with zero slope:

```math
c_s^2 = a + (b - a) t^2 (3 - 2t)
```

```math
P = P_k + \Delta_k \left( a t + (b - a) \left( t^3 - \frac{t^4}{2} \right) \right)
```

Pressure is therefore the exact integral of $`c_s^2`$ and is continuous by construction.

## TOV equations

For a static, spherically symmetric star:

```math
\frac{dP}{dr} = - \frac{(\varepsilon + P)(m + 4 \pi r^3 P)}{r (r - 2m)} , \qquad \frac{dm}{dr} = 4 \pi r^2 \varepsilon
```

The program integrates the pseudo-enthalpy $`h`$, defined by

```math
dh = \frac{dP}{\varepsilon + P}
```

which turns the pressure equation into

```math
\frac{dh}{dr} = - \frac{m + 4 \pi r^3 P}{r (r - 2m)}
```

$`h`$ stays smooth near the surface and crosses zero with finite slope. In the program's units:

```math
\frac{dh}{dr} = - \frac{L_\odot m + 4 \pi \kappa r^3 P}{r (r - 2 L_\odot m)} , \qquad \frac{dm}{dr} = \frac{4 \pi \kappa}{L_\odot} r^2 \varepsilon
```

Integration starts at $`r_0 = 10^{-4}`$ km from the regular central solution (geometrized units):

```math
h(r_0) = h_c - \frac{2 \pi}{3} (\varepsilon_c + 3 P_c) r_0^2 , \qquad m(r_0) = \frac{4 \pi}{3} \varepsilon_c r_0^3
```

## Numerical methods

### Pseudo-enthalpy tables (Simpson's rule)

For $`\varepsilon \ge \varepsilon_0`$, each EoS has a 1024-node logarithmic grid up to $`60\,\varepsilon_0`$:

```math
h_j = h_{j-1} + \frac{\Delta \varepsilon_j}{6} \left( f_{j-1} + 4 f_{\mathrm{mid}} + f_j \right) , \qquad f(\varepsilon) = \frac{c_s^2(\varepsilon)}{\varepsilon + P(\varepsilon)}
```

Below $`\varepsilon_0`$, one table per CET branch is integrated in $`x = \ln \varepsilon`$, with integrand $`\varepsilon\, c_s^2 / (\varepsilon + P)`$ and 64 subintervals per input interval. During TOV integration, $`P(h)`$ and $`\varepsilon(h)`$ are linear interpolations of these tables.

### Adaptive Runge–Kutta–Fehlberg 4(5)

The error estimate is the difference between the fifth- and fourth-order solutions, $`e_h`$ and $`e_m`$:

```math
E = \max \left( \frac{\vert e_h \vert}{\tau_a + \tau_r \vert h \vert} ,\ \frac{\vert e_m \vert}{\tau_a + \tau_r \vert m \vert} \right)
```

with $`\tau_r = 10^{-7}`$ and $`\tau_a = 10^{-10}`$. A step $`s`$ is accepted if $`E \le 1`$ or the step is at its minimum. The next step is

```math
s_{\mathrm{new}} = s \cdot \min \left( 4,\ \max \left( 0.2,\ 0.9\, E^{-1/5} \right) \right)
```

kept between $`10^{-6}`$ and $`0.5`$ km. A step is also capped near $`h / \vert dh/dr \vert`$ so it does not jump far past the surface. Each star is limited to 10,000 steps.

### Surface

The surface is reached when $`h \le 10^{-9}`$. The radius is corrected with the local slope:

```math
R = r + \frac{h \, r (r - 2 L_\odot m)}{L_\odot m} , \qquad M = m
```

### Maximum mass

Each EoS is solved at 768 central energy densities, log-spaced in $`[0.7\,\varepsilon_0, 60\,\varepsilon_0]`$. The largest mass $`M_j`$ is refined by a parabola in $`\ln \varepsilon_c`$:

```math
M_{\mathrm{TOV}} = M_j - \frac{(M_{j-1} - M_{j+1})^2}{8 (M_{j-1} - 2 M_j + M_{j+1})}
```

An EoS is accepted if $`M_{\mathrm{TOV}} \ge 2\, M_\odot`$.

### GPU execution

- Separate kernels generate EoSs, build tables, solve TOV, find the maximum mass and build rows.
- The TOV kernel runs one thread per (EoS, central density) pair, in double precision.
- Random numbers come from cuRAND Philox4x32-10. Each EoS and each row has its own subsequence, so results do not depend on batch size.
- Candidates are processed in batches of 2048 (about 38 MB of GPU memory). TOV launches are sized to stay well below the Windows GPU watchdog limit.

## Dataset construction

Each accepted EoS yields 100 observations.

### Inputs: 15 mass–radius pairs

1. Draw a mass $`M`$ uniformly from $`[\max(0.5, M_{\mathrm{obs,min}}),\ \min(M_{\mathrm{max}}, M_{\mathrm{obs,max}})]`$, where $`M_{\mathrm{max}}`$ is the largest mass on the computed sequence.
2. Keep it only if it lies in at least one of the 18 pulsar windows, $`\vert M - M_i \vert \le \Delta M_i`$, and on a rising part of the M–R curve.
3. Interpolate the radius $`R`$ linearly on that sequence.
4. Choose one matching window $`i`$ at random and add uniform noise within its half-widths:

```math
M' = M + U(-\Delta M_i, \Delta M_i) , \qquad R' = R + U(-\Delta R_i, \Delta R_i)
```

5. Sort the 15 pairs by $`M'`$.

### Targets: six sound speeds

```math
\varepsilon_t \sim U(0,\ 10\,\varepsilon_0) , \qquad y_t = c_s^2(\varepsilon_t) , \qquad t = 1, \ldots, 6
```

### Files

| File | Content |
|---|---|
| `neutron_star_dataset.csv` | 36 columns: `M1,R1,...,M15,R15,cs2_1,...,cs2_6` |
| `sampled_energy_densities.csv` | `row_id, eos_id, obs_id, eps_1..eps_6`, same row order |
| `accepted_mr_sequences*.csv` | M–R sequence per accepted EoS (central-density samples from the configured grid) |
| `accepted_eos_knots.csv` | knot values per accepted EoS |
| `eos_status.csv` | outcome and maximum mass of every candidate |
| `eos_acceptance_summary.csv` | counts, rejection rate, failures, seed |

The dataset has more rows than one Excel sheet can hold (1,048,576).

### Reference run

The following is the recorded reference run. Its configuration and results should be checked against the current source before being treated as a result from the latest implementation.

RTX 3050 6 GB Laptop GPU, seed 20241291:

| Item | Value |
|---|---|
| Candidate EoSs | 40,000 |
| Accepted EoSs | 31,573 |
| Rejection rate | 21.07 % |
| Failed TOV integrations | 0 |
| Dataset rows | 3,157,300 |

The paper does not report a rejection rate. No rate is enforced.

## Validation

| Check | Result |
|---|---|
| Maximum mass against SciPy `solve_ivp`, 40 distinct EoSs, both branches | largest difference $`6.2 \times 10^{-5}\, M_\odot`$ |
| TOV solver against published Hebeler *et al.* mass–radius values (CPU test harness) | within $`0.006\, M_\odot`$ and $`0.09`$ km for $`M \ge 0.5\, M_\odot`$ above $`n_0`$, except one entry |
| 60 targets from 10 EoSs recomputed from knots | largest error $`4.9 \times 10^{-7}`$ |
| All 3,157,300 rows: mass order, finite values, ranges, EoS IDs | no failures |
| M–R consistency, 200 rows (3,000 pairs) | no inconsistent pairs |

The one exception is the soft EoS at $`4.4\,n_0`$ (computed 1.515, published 1.55). The neighbouring entries are consistent with a possible typographical error in the reference table; however, this discrepancy has not been independently confirmed. These checks test the numerics, not the modelling choices.

The comparison covers 40 distinct EoSs from both CET branches. The original validation record does not specify the EoS interpolation, central-energy-density grid, integration tolerances, or surface treatment used by each solver. These settings should be recorded before interpreting the difference as a reproducible solver-to-solver comparison.

## Build and run

Requirements: CUDA Toolkit 12.x or 13.x and a C++17 compiler.

Windows, from a Visual Studio developer shell:

```bash
nvcc -std=c++17 -O2 -arch=sm_86 ns_eos_dataset.cu -o ns_eos_dataset.exe
./ns_eos_dataset.exe --seed 20241291 --candidates 40000 --obs 100 --rows-per-file 4000000
```

Linux:

```bash
nvcc -std=c++17 -O3 -arch=sm_86 ns_eos_dataset.cu -o ns_eos_dataset
./ns_eos_dataset --seed 20241291 --candidates 40000 --obs 100 --rows-per-file 4000000
```

## Known limitations

The most important dataset-design limitation is the mismatch between the pointwise targets and the input representation: the target sampling locations are not supplied to a model that is expected to predict the corresponding sound-speed values.

- **The pointwise targets are not identifiable from the current input representation.** Each sound-speed target corresponds to an independently sampled energy density, but these sampling locations are not included in the 30 mass–radius input features. Consequently, the model must infer pointwise sound-speed values without knowing the energy densities at which they are evaluated. In an initial held-out evaluation, the baseline model explained approximately 11 % of the target variance. Including the sampled energy densities as additional inputs, or predicting the EoS knot values directly, would provide a more appropriate formulation.
- **High-density sound-speed values are weakly constrained by the M–R inputs.** In an initial baseline regression evaluated on held-out EoSs, the first two knots achieved $`R^2`$ scores of 0.90 and 0.99, respectively. Predictive performance decreased substantially at higher densities, reaching 0.24 at $`4\,\varepsilon_0`$, 0.09 at $`5.5\,\varepsilon_0`$, and approximately zero beyond that. This indicates that the available M–R observations provide progressively less information about the higher-density sound-speed profile. The exact baseline model and train/test EoS counts should be reported with any reproduction of these scores; they are not specified in the current experiment notes.
- **The final sound-speed knot is constant.** The value at $`90\,\varepsilon_0`$ is fixed at the conformal value $`1/3`$ for every generated EoS. It therefore contains no predictive information and should be excluded from supervised learning targets.
- **Split by EoS.** Rows sharing an `eos_id` must stay on the same side of a train/test split. The 100 observations generated from one EoS share the same underlying physical model and must not be treated as independent EoSs when partitioning the data.

## Implementation choices

| Choice | Note |
|---|---|
| Uniform random knot values with a floor of $`10^{-6}`$ | keeps the EoS invertible |
| Fair coin between soft and stiff CET | per EoS |
| Exact 1/3 at the last knot, with a smoothstep approach | the paper does not give the form |
| Quadratic overlap | matches both pressures and the lower slope |
| Monotone cubic table interpolation | preserves monotonicity |
| Uniform mass sampling and uniform noise, pairs sorted by mass | the paper leaves details open |
| Target energy densities drawn at random for each row | the paper predicts values at fixed points |
| 100 observations per EoS | the paper mentions both 50 and 100 |

## References

1. S. Chatterjee, H. Sudhakaran, R. Mallick, *Analyzing the speed of sound in neutron star with machine learning*, Eur. Phys. J. C **84**, 1291 (2024). [doi:10.1140/epjc/s10052-024-13668-8](https://doi.org/10.1140/epjc/s10052-024-13668-8)
2. K. Hebeler, J. M. Lattimer, C. J. Pethick, A. Schwenk, *Equation of state and neutron star properties constrained by nuclear physics and observation*, Astrophys. J. **773**, 11 (2013). [doi:10.1088/0004-637X/773/1/11](https://doi.org/10.1088/0004-637X/773/1/11)
3. E. Kreyszig, *Advanced Engineering Mathematics*, Sec. 21.1.
