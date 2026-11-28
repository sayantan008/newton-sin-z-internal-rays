# Newton's method for sin z: common boundaries and internal rays

Python code for the figures and numerical checks of the paper *Common boundaries and internal rays of the immediate basins of Newton's method for sin z*.

Newton's method for `sin z` is the map `f(z) = z − tan z`. Its fixed points are the zeros `kπ` of `sin z`, and the immediate basin of `0` is denoted `U_0`. The lines `Re z = ±π/2` lie in the common boundary of neighbouring basins, and on the line `Re z = π/2` the map acts as `f(π/2 + it) = π/2 + i h(t)` with `h(t) = t − coth t`. The code computes the basin `U_0`, its internal rays `R(θ)` for angles `θ = k/(2·3^n)`, the leaves of the lamination, the conjugacy `H` with the doubling map, and the harmonic measure of the limbs of `U_0`.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/nsin.py` | Shared functions: the Newton map `f`, the function `h` and its inverse branches, the membership test for `U_0` (Remark 3.1), the inverse branch `G` (Lemma 3.7), internal rays, leaves, the Cantor function, the conjugacy `H` (Corollary 2.4) and the Böttcher angle on `U_0`. |
| `scripts/make_figures.py` | Draws the seven figures of the paper as PDF and PNG. |
| `scripts/verify.py` | Numerical checks of the constants, identities, lemmas and theorems of the paper. Prints `PASS` or `FAIL` for each check. |
| `scripts/mc_limbs.py` | Monte Carlo test of the harmonic measure of the limbs with a random walk started at `0`, compared with the prediction `2^n/(2·3^n)` for level `n`. |

## Figures

| Paper | File | Content |
|---|---|---|
| Figure 1 | `fig_basins` | the immediate basins `U_{-1}`, `U_0`, `U_1` and the other Fatou components; (a) `\|Re z\| ≤ 3.6`, `\|Im z\| ≤ 3`; (b) zoom at the pole `π/2`; (c), (d) zooms at `π/2 + 0.45i` of width 0.1 and 0.01 |
| Figure 2 | `fig_largest_disc` | (a) the disc `D(0, x*)` of Proposition 2.2; (b) zoom at `x*` |
| Figure 3 | `fig_internal_rays` | (a) the internal rays `R(k/18)`, `0 ≤ k ≤ 17`, and `R(1/4)`, `R(3/4)` of `U_0`; (b) the region between `x*` and `π/2` |
| Figure 4 | `fig_lamination` | (a) the leaves of levels 0 to 6; (b) the rays of the leaves of levels 0 to 3 in `U_0` |
| Figure 5 | `fig_boundary_dynamics` | (a) `f` on the line `Re z = π/2`; (b) the conjugacy `H` of Corollary 2.4; (c) the landing points on `Re z = π/2` |
| Figure 6 | `fig_limbs` | (a) harmonic measure of the limbs, seen from `0`; (b) zoom at the pole `π/2` |
| Figure 7 | `fig_quarter_strip` | (a) the quarter-strip `Q`; (b) its image `Ω` under `f` (Lemma 3.7) |

The figures are in [`figures/`](figures/), each as a PDF and as a PNG. The PNGs are at 2400 dpi, except `fig_basins`, which is at 1800 dpi because the figure is taller.

**Figure 1.** The immediate basins U₋₁, U₀, U₁ and the other Fatou components, with zooms at the line Re z = π/2.

![Figure 1: The immediate basins U₋₁, U₀, U₁ and the other Fatou components, with zooms at the line Re z = π/2](figures/fig_basins.png)

**Figure 2.** The largest disc D(0, x\*) in U₀.

![Figure 2: The largest disc D(0, x*) in U₀](figures/fig_largest_disc.png)

**Figure 3.** Internal rays of U₀.

![Figure 3: Internal rays of U₀](figures/fig_internal_rays.png)

**Figure 4.** The landing relation: the leaves and their rays.

![Figure 4: The landing relation: the leaves and their rays](figures/fig_lamination.png)

**Figure 5.** The dynamics on the common boundary.

![Figure 5: The dynamics on the common boundary](figures/fig_boundary_dynamics.png)

**Figure 6.** Harmonic measure of the limbs, seen from 0.

![Figure 6: Harmonic measure of the limbs, seen from 0](figures/fig_limbs.png)

**Figure 7.** The quarter-strip Q and its image Ω.

![Figure 7: The quarter-strip Q and its image Ω](figures/fig_quarter_strip.png)

## Requirements

Python 3.8 or newer, with NumPy and Matplotlib:

```bash
pip install -r requirements.txt
```

## Usage

Draw all seven figures into the folder `figures`:

```bash
python scripts/make_figures.py figures
```

Draw only some of them by adding their figure numbers in the paper:

```bash
python scripts/make_figures.py figures 1 3
```

Run the numerical checks; the last line reads `ALL CHECKS PASS` when every check passes:

```bash
python scripts/verify.py
```

Run the Monte Carlo test, optionally with a grid spacing and a number of walkers (defaults `0.0125` and `30000`):

```bash
python scripts/mc_limbs.py 0.0125 30000
```

### Run time

All seven figures take about 5 minutes and need about 10 GB of RAM. `verify.py` takes about half a minute and `mc_limbs.py` about 20 seconds with the default settings. For quicker, smaller figures, lower the `dpi` values and the grid sizes passed to `basin_image` and `limb_image` in `make_figures.py`.


### Author 

Sayantan Chakraborty
