# Desk study 7: can passive mmW radiometry rescue long-gun identification on approach? (preregistered 2026-10-20, before any study-7 simulation)

Approved by the user on 2026-10-20 (`HANDOVER_FOR_CURSOR.md` §7.A2). Updated before any Study 7 simulation results:
1. Monostatic specular tolerance is $\pm\arctan(D/2R)/2$ ($\pm 1.9^\circ$ at $15\text{ m}$, $\pm 3.6^\circ$ at $8\text{ m}$ for $D=2\text{ m}$).
2. At standoff geometry, vertical barrels and sensor-facing plates reflect the warm near-horizon environment behind the sensor ($\approx 260\text{–}290\text{ K}$), not the cold zenith sky; only upward-tilted facets see cold sky.
3. **Pre-results correction on skin reflectance/emissivity.** Owda et al., *Sensors* 20(5):1480 (2020), *"The Reflectance of Human Skin in the Millimeter-Wave Band"*, reports skin **power reflectance** $R_{\text{skin}} = 0.615 \pm 0.088$ ($n=50$) at $80\text{–}100\text{ GHz}$. There was no naming inversion in the active simulator: that number is already stored as reflectance. Study 7 uses $\varepsilon_{\text{skin}} = 1 - R_{\text{skin}}$. The unchanged `make_scene_b` clip is $R \in [0.323, 0.83]$, so the realized emissivity is $\varepsilon \in [0.17, 0.677]$ (mean $0.385$), inside the requested clip $[0.17, 0.68]$. The direct 95 GHz measurement in Owda et al., *Bioelectromagnetics* 38(7):559–569 (2017), is consistent with this: emissivity $0.2\text{–}0.7$, mean $0.413$, on 30 volunteers. `physics_model.py` and Studies 1–6 are not modified.
4. **Pre-results correction withdrawing the 250 GHz reflectance shift.** An earlier draft set $R_{\text{skin},250} = R_{\text{skin},94} - 0.14$ and cited Ziskin et al., *IEEE Trans. Microw. Theory Tech.* 66(11):5136 (2018), together with Alekseev & Ziskin, *Bioelectromagnetics* 28(5):331 (2007). That IEEE citation does not identify a Ziskin skin-permittivity paper, and Alekseev & Ziskin 2007 measured $37\text{–}74\text{ GHz}$ only. Owda et al. 2017's half-space model does rise from about $0.4$ to $0.8$ between $30$ and $300\text{ GHz}$, but the same paper's model is $0.66\text{–}0.68$ at $95\text{ GHz}$ while the measured mean is $0.413$. Study 7 therefore reuses the Owda 2020 reflectance draw at $250\text{ GHz}$. This does not claim the reflectance is frequency-independent. It refuses an uncited shift that would raise mean emissivity from $0.385$ to about $0.525$.

## 1. Why
In `Study 4` (`physics/REPORT_STUDY4.md`), active monostatic radar ($78\text{ GHz}$, $1\text{ m}$ and $2\text{ m}$ apertures at $25, 15, 8\text{ m}$) failed to identify a long gun on an approaching person (`T1` AUROC $0.51\text{–}0.60$, max benign false alarms $86\text{–}94\%$) for two physical reasons:
1. **Specular reflection away from a small aperture ($\theta \to 2\theta$):** tilting a mirror by $\theta$ deflects the monostatic return by $2\theta$. At $15\text{ m}$, a $2\text{ m}$ aperture subtends $\pm 3.8^\circ$, so a flat metal receiver or magazine must face the array within $\pm 1.9^\circ$ ($\pm 3.6^\circ$ at $8\text{ m}$) or its specular beam misses the array completely. Under a coat, mean rifle contrast was $-0.7$ to $+0.7\text{ dB}$.
2. **Coherent Rayleigh speckle:** rough skin and clothing interfere coherently, creating high-variance background clutter.

**Passive millimetre-wave (mmW) radiometry** operates under different physics, with both advantages and geometric limits that must be modelled honestly:
- **Incoherent image formation (no speckle):** the sensor measures apparent brightness temperature $T_{\text{app}}(x,y)$ blurred by the one-way diffraction point-spread function $\text{PSF}(x,y) \propto \operatorname{sinc}^2(\frac{D x}{\lambda R})\operatorname{sinc}^2(\frac{D y}{\lambda R})$ with additive radiometric thermal noise $\Delta T$ (NETD).
- **Standoff reflection geometry (horizon vs sky):** because the sensor and person are at roughly the same height ($1.2\text{ m}$), the line of sight $\hat{\mathbf{d}}$ is nearly horizontal ($d_y \approx y_f / R$).
  - A **vertical cylinder** (such as a vertically carried barrel or crutch) has horizontal surface normals ($n_y \approx 0$), so its specular reflection $\hat{\mathbf{r}} = \hat{\mathbf{d}} - 2(\hat{\mathbf{d}}\cdot\hat{\mathbf{n}})\hat{\mathbf{n}}$ also points nearly horizontally ($r_y \approx d_y \approx 0$) into the **near-horizon environment behind the sensor** (buildings, trees, and thick low-elevation atmosphere at $\approx 260\text{–}290\text{ K}$), *not* the cold zenith sky.
  - Only **upward-tilted facets** ($n_y > 0$, such as the upper half of a diagonally carried barrel/handguard or an upward-tilted flat face) reflect high-elevation cold sky ($60\text{–}150\text{ K}$).
  - Because skin at both Study 7 bands uses the Owda 2020 draw (mean $R = 0.615$, so mean $\varepsilon = 0.385$), a metal facet and skin that see the same environment differ by $\tau_{\text{cloth}}\varepsilon(T_{\text{skin}} - T_{\text{env}})$ with $T_{\text{skin}} = 307\text{ K}$. Before clothing loss ($\tau = 1$) the mean contrast is **$4.6\text{ K}$** indoors ($295\text{ K}$), **$8.5\text{ K}$** against a $285\text{ K}$ horizon, and **$12.3\text{ K}$** against a $275\text{ K}$ horizon. The reflectance clip gives **$2.0\text{–}8.1\text{ K}$** indoors. Facets whose reflection enters the cold sky are larger: about **$39\text{ K}$** at the $94\text{ GHz}$ $10^\circ$ sky temperature ($206\text{ K}$) and about **$96\text{ K}$** at zenith ($58\text{ K}$), still before clothing loss.
- **Resolution trade-off:** one-way passive cross-range resolution is $\Delta x_{\text{passive}} = \frac{\lambda R}{D}$, which is **twice as coarse** at the same frequency and aperture as active monostatic $\frac{\lambda R}{2D}$.
- Both commercial standoff systems identified in `research/MARKET_CHECK_2026-10-19.md` (QinetiQ SPO-NX and Thruvision) are passive radiometers.

---

## 2. Common Design (Shared with `Study 4` Part B)
- **Classes (8):** `none`, `rifle`, `shotgun`, `umbrella`, `crutch`, `tripod`, `laptop`, `water_bottle` (`LONG_GUNS = ("rifle", "shotgun")`).
- **Carry modes (3):** `front_vertical` (under coat), `front_diagonal` (under coat), `side_leg` (exposed at the side), balanced per class and split via `physics_study4.modes_for`.
- **Draws and splits:** 300 train (indices $0\text{–}239$ fit, $240\text{–}299$ validation) and 100 test draws per class ($3{,}200$ total draws).
- **Identical seeds and scenes:** `SEED_ROOT = 2028`, using `physics_study4.seed_for(4, ci, i, split)` and the exact same `(body_seed, obj_seed, noise_seed, yaw_seed)` streams as `Study 4` Part B. Every draw has the identical body, object dimensions, placement, coat draw, and per-look yaws ($\text{yaw} + \text{jit}_l$ at $25, 15, 8\text{ m}$) as `Study 4` Part B.
- **Body coverage:** `make_scene_b` from `tools/physics_study4_geometry.py`.

---

## 3. Passive Radiometric Forward Model

### 3.1 Facet Apparent Brightness Temperature
For every facet $f$ with centre $\mathbf{c}_f = (x_f, y_f, z_f)$, unit normal $\hat{\mathbf{n}}_f$ (pointing toward the sensor when $n_{f,z} < 0$), power reflectance $R_f \in [0, 1]$, emissivity $\varepsilon_f = 1 - R_f$, and physical temperature $T_{\text{phys},f}$:

1. **Viewing & Specular Reflection Direction:**
   - Unit line-of-sight vector from sensor origin $(0,0,0)$ to facet: $\hat{\mathbf{d}}_f = \mathbf{c}_f / \|\mathbf{c}_f\|$.
   - Only front-facing facets ($\cos\theta_f = -(\hat{\mathbf{d}}_f \cdot \hat{\mathbf{n}}_f) > 0$) are visible; back-facing facets are culled.
   - Specularly reflected ray direction into the environment:
     \[
     \hat{\mathbf{r}}_f = \hat{\mathbf{d}}_f - 2(\hat{\mathbf{d}}_f \cdot \hat{\mathbf{n}}_f)\hat{\mathbf{n}}_f
     \]
     with elevation sine $r_{f,y} = \hat{\mathbf{r}}_f \cdot \hat{\mathbf{y}} \in [-1, 1]$.

2. **Environmental Brightness Temperature $T_{\text{env}}(r_y; \text{scene}, f_c)$:**
   - **`indoor` scene:** Isothermal room enclosure at $T_{\text{indoor}} = 295.0\text{ K}$ for all ray directions, with background wall temperature $T_{\text{bg}} = 295.0\text{ K}$.
   - **`outdoor` scene (slant-path sky + warm horizon clutter + ground):**
     - **Downward rays ($r_y \le 0$):** ground thermal brightness temperature $T_{\text{ground}} = 285.0\text{ K}$.
     - **Near-horizon clutter band ($0 < r_y \le \sin 10^\circ \approx 0.1736$):** in a school approach environment, rays within $10^\circ$ above the horizon strike surrounding buildings, trees, fences, or thick horizon air mass behind the sensor. For $r_y \in (0, \sin 10^\circ]$, $T_{\text{env}}(r_y)$ interpolates linearly from $T_{\text{ground}} = 285.0\text{ K}$ at $r_y = 0$ to the unobstructed slant-path sky temperature at $r_y = \sin 10^\circ$ ($\approx 206\text{ K}$ at $94\text{ GHz}$, $\approx 276\text{ K}$ at $250\text{ GHz}$). Thus a strictly vertical barrel ($r_y \approx y_f / R \in [-0.03, +0.03]$) sees warm horizon surroundings ($\approx 270\text{–}285\text{ K}$), not cold sky.
     - **Sky above the horizon band ($r_y > \sin 10^\circ$):** standard plane-parallel slant-path atmospheric emission profile with zenith optical depth $\tau_z(f_c)$:
       \[
       T_{\text{sky}}(r_y) = T_{\text{atm}}\!\left(1 - \exp\!\left(-\frac{\tau_z(f_c)}{r_y}\right)\right) + T_{\text{cmb}}\exp\!\left(-\frac{\tau_z(f_c)}{r_y}\right)
       \]
       with $T_{\text{atm}} = 285.0\text{ K}$, $T_{\text{cmb}} = 2.7\text{ K}$, and ASSUMED clear-sky zenith optical depth:
       - $\tau_z(94\text{ GHz}) = 0.22$ (zenith $T_{\text{sky}}(1) = 58.3\text{ K}$, $30^\circ$ elevation $T_{\text{sky}}(0.5) = 103.3\text{ K}$, $10^\circ$ elevation $T_{\text{sky}}(0.174) = 205.5\text{ K}$);
       - $\tau_z(250\text{ GHz}) = 0.60$ (zenith $T_{\text{sky}}(1) = 129.4\text{ K}$, $30^\circ$ elevation $T_{\text{sky}}(0.5) = 198.4\text{ K}$, $10^\circ$ elevation $T_{\text{sky}}(0.174) = 276.1\text{ K}$).
     - **Background behind the person:** $T_{\text{bg}} = 285.0\text{ K}$.

3. **Surface Temperatures, Skin Emissivity & Material Reflectances (ASSUMED where noted):**
   - **Skin:** physical temperature $T_{\text{skin}} = 307.0\text{ K}$ ($34^\circ\text{C}$, as in `tools/physics_passive_thermal.py`).
     - **At $94\text{ GHz}$ and at $250\text{ GHz}$:** per-draw skin power reflectance is the exact draw from `make_scene_b` ($R \sim \mathcal{N}(0.615, 0.088)$ clipped to $[0.323, 0.83]$, Owda et al., *Sensors* 20(5):1480, 2020). Emissivity is $\varepsilon = 1 - R \in [0.17, 0.677]$, mean $0.385$. The same draw is used at both bands (correction 4 above).
   - **Carried object:**
     - Metal parts (`metal=True`): $R_f = 1.0, \varepsilon_f = 0.0$ (pure reflector).
     - Dielectric parts (`metal=False`, polymer/wood stock/handle/shell): $R_f$ from `make_scene_b` ($0.07$ polymer, $0.03$ wood, $0.10$ composite), $\varepsilon_f = 1 - R_f$, physical temperature $T_{\text{obj}} = 300.0\text{ K}$ under a coat (`front_vertical`, `front_diagonal`) and $295.0\text{ K}$ when held at the side (`side_leg`).

4. **One-Way Fabric & Coat Transmission ($\tau$):**
   - In `make_scene_b`, two-way clothing loss $L_{2\text{w,cloth}} \sim \mathcal{U}(0, 6)\text{ dB}$ and under-coat loss $L_{2\text{w,coat}} \sim \mathcal{U}(1, 5)\text{ dB}$ are drawn per scene.
   - One-way dB loss at $94\text{ GHz}$ is $\frac{1}{2} L_{2\text{w}}$, and at $250\text{ GHz}$ is $1.0 \times L_{2\text{w}}$ ($2\times$ one-way dB loss at $250\text{ GHz}$ vs $94\text{ GHz}$, consistent with Bjarnason 2004).
   - One-way power transmission: $\tau_{\text{skin}} = 10^{-L_{1\text{w,cloth}}/10}$ for skin facets; $\tau_{\text{obj}} = 10^{-(L_{1\text{w,cloth}} + L_{1\text{w,coat}})/10}$ for under-coat objects, and $\tau_{\text{obj}} = 1.0$ for exposed `side_leg` objects.
   - Fabric physical temperature $T_{\text{fabric}} = 301.0\text{ K}$ (midway between skin and ambient); weak fabric reflectance $R_{\text{cloth}} = 0.01$.
   - Apparent temperature of facet $f$ toward the sensor:
     \[
     T_{\text{app},f} = \tau_f \Big((1 - R_f) T_{\text{phys},f} + R_f T_{\text{env}}(r_{f,y})\Big) + (1 - \tau_f)(1 - R_{\text{cloth}}) T_{\text{fabric}} + (1 - \tau_f) R_{\text{cloth}} T_{\text{env}}(r_{f,y})
     \]
     (which satisfies Kirchhoff's law: when $T_{\text{phys},f} = T_{\text{fabric}} = T_{\text{env}} = T_0$, $T_{\text{app},f} \equiv T_0$ for any $R_f, \tau_f, R_{\text{cloth}}$).

### 3.2 Area-Accurate Z-Buffered Projection, Diffraction Blur & Radiometer Noise
1. **Z-Buffered Scene Grid ($240 \times 240$ over $1.2 \times 1.2\text{ m}$, $5\text{ mm}$ pitch):**
   - Initialize grid to $T_{\text{bg}}$.
   - Because cylinder strips in `make_scene_b` are $2\text{ cm}$ long ($4\times$ the $5\text{ mm}$ grid pitch), any facet with side length $s_u > 3.5\text{ mm}$ or $s_v > 3.5\text{ mm}$ is subdivided along its local $(\hat{\mathbf{u}}, \hat{\mathbf{v}})$ axes to $\le 3.5\text{ mm}$ sub-samples before z-buffer projection onto $(x, y) \in [-0.6, +0.6]\text{ m}$ (nearest $z$ wins, so carried objects solidly occlude skin behind them without inter-centre pinhole gaps).
2. **One-Way Diffraction-Limited Aperture Blur:**
   - Convolve the $240 \times 240$ temperature map (padded with $T_{\text{bg}}$ to avoid wrap-around) via 2D FFT with the unit-summed square-aperture incoherent power PSF:
     \[
     \text{PSF}(\Delta x, \Delta y) \propto \operatorname{sinc}^2\!\left(\frac{D \Delta x}{\lambda R}\right) \operatorname{sinc}^2\!\left(\frac{D \Delta y}{\lambda R}\right)
     \]
   - Resample to $128 \times 128$ (`N_OUT = 128`, matching `Study 4`).
3. **Radiometer Thermal Noise ($\Delta T$):**
   - Add zero-mean Gaussian radiometer noise correlated at the optical PSF scale (drawn from a 64-entry class-independent noise pool per configuration using `Study 4`'s `perm[il]` noise-slot permutation, normalized to unit RMS and scaled by $\Delta T \in \{0.5, 1.0, 2.0\}\text{ K}$).
   - **Standardization for learners:** subtract the per-image median $T_{\text{med}}$ and divide by a fixed temperature scale $T_{\text{scale}} = 10.0\text{ K}$ (`L = (T_img - T_med) / 10.0`, stored as `float16` with `med = T_med` as `float32`), so a $\pm 20\text{ K}$ contrast maps to $[-2, +2]$, matching `Study 4`'s CNN clip range $[-2, 4]$.

---

## 4. Configurations Tested

- **Bands ($f_c$):** `94G` ($94\text{ GHz}$) and `250G` ($250\text{ GHz}$).
- **Apertures ($D$):** `0.5` ($0.5\text{ m}$) and `1.0` ($1.0\text{ m}$), the realistic optical aperture sizes for passive mmW cameras.
- **Scenes (reported separately):** `outdoor` (slant-path sky + warm horizon + ground) and `indoor` ($295\text{ K}$ room).
- **Ranges / Looks ($R$):** $25\text{ m}, 15\text{ m}, 8\text{ m}$ (evaluated both as single looks and as cumulative multi-look fusions `{25}`, `{25,15}`, `{25,15,8}`, identical to `Study 4` Part B).
- **Radiometer noise ($\Delta T$):**
  - **Primary:** $\Delta T = 1.0\text{ K}$ across all 8 $(\text{band} \times \text{aperture} \times \text{scene})$ configurations.
  - **Noise sensitivity sweep:** $\Delta T \in \{0.5\text{ K}, 1.0\text{ K}, 2.0\text{ K}\}$ on the $D = 1.0\text{ m}$ configurations.

---

## 5. Tasks, Learners, Controls & Decision Rules

- **Tasks:**
  - **Primary (`T1`):** long gun (`rifle`, `shotgun`) vs all 6 benign classes (`umbrella`, `crutch`, `tripod`, `laptop`, `water_bottle`, `none`).
  - **Secondary (`T0`):** any carried object vs `none`.
  - **Pairwise diagnostics:** `rifle` vs `umbrella`, `crutch`, and `tripod`, plus breakdown by carry mode (`front_vertical`, `front_diagonal`, `side_leg`) and mean object temperature contrast $\Delta T_{\text{obj}}$ (K) in the object footprint vs the matched empty torso.
- **Learners:** `Study 4`'s `L1` (regularized logistic regression on rotation/translation-tolerant summary features) and `L2` (3-seed CNN ensemble, seeds `2026, 2027, 2028`), selected per `(config, range, task)` by validation AUROC (ties to `L1`).
- **Fusion rule:** mean of the chosen learners' per-look logits over `{25}`, `{25,15}`, `{25,15,8}` (identical to `Study 4`; any max-over-looks check is strictly a labelled post-hoc diagnostic reporting both sensitivity and false alarms).
- **Leakage control (mandatory):**
  - Matched object-free scene (`include_object=False`, identical body seed, clothing loss, yaw, and noise realization) substituted inside the dilated object footprint (`dil = min(lambda * R / D, 0.3) + 2 * pitch`).
  - Leakage-masked AUROC must be $< 0.60$.
- **Decision rule ("Detectable", unchanged from `Study 4`):**
  - `T1` test AUROC $\ge 0.90$,
  - every benign class false-alarm rate $\le 20\%$ at the validation $90\%$-sensitivity threshold,
  - test sensitivity $\ge 0.85$ at that threshold, and
  - leakage-masked AUROC $< 0.60$.
- **Direct comparison with `Study 4` Active Radar:**
  - Report $\Delta\text{AUROC}$ and $\Delta\text{max benign FA}$ against `Study 4` Part B's active $1\text{ m}$ and $2\text{ m}$ baselines at the same ranges and draws (`results/physics/study4/partB.json`). Differences $< 0.03$ AUROC or $< 5\text{ pp}$ false alarms are not interpreted.

---

## 6. Gates Before Running

- **G1 (Unit Tests, `tests/test_physics_study7.py`):**
  1. Specular reflection vector $\hat{\mathbf{r}}$ and sky/horizon/ground mapping: a horizontal upward-facing mirror ($n_y = 1$) reflects zenith sky ($58.3\text{ K}$ at $94\text{ GHz}$); a vertical barrel or vertical mirror at eye level ($n_y = 0$) reflects the warm near-horizon band ($\approx 280\text{–}285\text{ K}$), *not* cold sky; a downward-tilted mirror reflects ground ($285\text{ K}$).
  2. In an isothermal environment ($T_{\text{env}} = T_{\text{skin}} = T_{\text{obj}} = T_{\text{fabric}} = 295\text{ K}$), every object and body has zero contrast ($\Delta T = 0$ everywhere), proving Kirchhoff's law ($\varepsilon + R = 1$).
  3. Sub-sampled facet rasterization leaves zero pinhole gaps along a $2\text{ cm}$-segmented rifle barrel.
  4. One-way PSF width matches $\lambda R / D$, and 2D FFT convolution of a uniform temperature field preserves its exact constant value.
  5. Matched-empty scene (`include_object=False`) is bit-identical to `kind="none"` for the same `body_seed` and `yaw`.
  6. Full evaluation pipeline runs cleanly on synthetic data and enforces the `detectable` and leakage rules.
- **G2 (Smoke):** 2 draws per class under `--root`, checking shapes, finite values, and runtime projection without reading metrics.
