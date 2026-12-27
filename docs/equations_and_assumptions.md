# Equations and assumptions

Model revision `bms-fp-2.0.0`. Status: **SYNTHETIC / UNCALIBRATED**. Every constant below is a rounded handbook value, a published correlation or a fitted reduced-model constant. None comes from a site.

Units inside the engine: kmol, kJ, K, s, kW, Pa. One kW for one second supplies one kJ.

## Control volume and state

The control volume is the furnace from the feeder inlet to the gas uptake, including lining and shell. The gas train and slag leaching are separate volumes with their own balances.

| State | Meaning |
|---|---|
| $n_{p,j}$ | kmol of species $j$ in phase $p$: charge B, slag S, metal droplets D, alloy M, freeze lining Z, freeboard gas G |
| $H_r$ | kJ in five regions: charge, slag with droplets, alloy, freeze lining, gas |
| $T_{w,i}$ | wall temperatures, 3 walls with 8 nodes each |
| $q_1, q_2$ | kmol in two feeder lag tanks (transport delay) |
| $t_w$ | remaining working lining in the slag zone |

## Element balance

$$\frac{dn_{p,j}}{dt} = F^{in}_{p,j} - F^{out}_{p,j} + \sum_r \nu_{p,j,r}\,\dot\xi_r + \sum_q \left(J_{q\to p,j} - J_{p\to q,j}\right)$$

$$R_e = N_e(t_0) + \int (F_{e,in}-F_{e,out})\,dt - N_e(t_1), \qquad N_e=\sum_{p,j}A_{e,j}\,n_{p,j}$$

There are 61 reactions. $\mathbf{A}\boldsymbol\nu=0$ is asserted at import. Extents pass a shared-reactant limiter before they are applied, so no species can go negative and competing reductions cannot use the same carbon twice. Taps debit the bath and credit the product stream once, at the composition of that instant.

Nineteen balances are carried: eighteen elements and X, the unassayed matter, tracked by mass so that an assay gap stays visible.

## Assay reconstruction

Species masses $m$ per 100 kg dry feed solve a non-negative least-squares problem with a weak allocation prior:

$$\min_{m\ge 0}\ \sum_e\left(\frac{(Wm)_e-a_e}{\sigma_e}\right)^2+\sum_j\left(\frac{m_j-m_j^0}{s_j}\right)^2$$

Oxygen and hydrogen are not assayed, so they are inferred and labelled so. Assays above 100.5 wt% are rejected. Wet mass converts as $m_{dry}=m_{wet}(1-w)$.

## Energy balance

$$h_j(T)=\Delta H^\circ_{f,j}(298.15)+C_{p,j}(T-298.15)+\Delta h_{fus,j}$$

$$\frac{dH_{cv}}{dt}=\sum F_{in}h_{in}-\sum F_{out}h_{out}+\eta_{el}P_{meter}-Q_{side}-Q_{hearth}-Q_{roof}-Q_{open}$$

Formation enthalpies are carried by every species, so reaction heat appears only through inventories and is never added a second time. Region temperatures are recovered from enthalpy and composition. $C_p$ is an effective constant over about 298 to 1900 K. This is the largest simplification in the thermal data.

## Thermodynamics

$$\Delta G^\circ=a+bT=-RT\ln K$$

$$x^{eq}_{MO}=\frac{\left(\gamma_M x_M\right)^{\nu_M}}{\gamma_{MO}\,K_C}\quad\text{for}\quad \text{MO}_y+y\,\text{C}\rightarrow \text{M}+y\,\text{CO}$$

Standard states are liquid metal, pure oxide and gas at 1 atm. Activity coefficients are constants, identified against the published cases together with the kinetic constants. The equilibrium view solves one alloy, one slag, ideal gas and optional graphite by mass action. It replaces neither a licensed database nor a phase diagram. A single liquid alloy is assumed, so Cu-rich and Co-rich metal separation is not represented. A separate screening rule warns when it is likely (Cu 25 to 85 wt% with Co + Fe above 15 wt%).

## Kinetics

Charge bed reactions follow a first-order Arrhenius law:

$$k=k_{1273}\exp\left[-\frac{E_a}{R}\left(\frac1T-\frac1{1273.15}\right)\right],\qquad \Delta\xi=\left(1-e^{-k\Delta t}\right)n_{key}/\nu_{key}$$

Slag reduction by carbon, with a reversible driving force:

$$\dot\xi_{MO}=\frac{k_{sc}\,r_{MO}\,a_C\,\phi_C\,A_b}{V_s}\,f_T f_\mu f_{liq}\left(x_{MO}-x^{eq}_{MO}\right)^+ n_{S}$$

$\phi_C=n_C/(n_C+n_{ref})$ is the carbon coverage, $f_\mu=(0.35/\mu)^{1/4}$ the mass-transfer correction for slag viscosity, and $f_{liq}$ switches the reaction off as the slag freezes. Slag and alloy exchange Ni, Co, Cu, Fe, Mn, Si, P, S and C across their interface with the same form.

Charge dissolution into slag:

$$k_{diss}=k_d\,s\,f_{liq}\exp\left[-14000\left(\frac{1}{T_f}-\frac{1}{1600}\right)\right],\qquad \Delta n_j=n_{B,j}\left(1-e^{-k_{diss}\,\rho_j\Delta t}\right)$$

Here $s$ is the stirring factor of the furnace type, $T_f$ the mean of slag and charge temperature, and $\rho_j$ the relative rate of oxide $j$ (Li₂O 1.8, FeO 1.6, CaO 1.0, SiO₂ 0.9, Al₂O₃ 0.7).

## Lithium and fluorine

$$\text{Li}_2\text{O}+\text{C}\rightarrow 2\,\text{Li}_{(g)}+\text{CO},\qquad p_{Li}=\sqrt{K\,a_{Li_2O}},\qquad \ln\gamma_{Li_2O}=-\left(\lambda_{Si}x_{SiO_2}+\lambda_{Al}x_{Al_2O_3}-\lambda_{Ca}x_{CaO}\right)\frac{1873}{T}$$

$$\dot n_{Li}=\frac{k_g\,P}{R\,T}A_b\left[(1-f_h)\,p_{Li}(T_s)+3f_h\,p_{Li}(T_h)\right]\phi_C$$

An arc hot spot covers 12% of the bath and is up to 164 K hotter. Silica and alumina hold lithium in the slag. Lime, carbon and heat drive it to the gas. The lime term is new in revision 2. In a graphite crucible the wall also supplies carbon, so $\phi_C$ is not allowed below 0.19 there. LiF evaporates from its own vapour pressure times a fitted factor of 1.14. HF from binder pyrolysis is captured by Li₂O and Li₂CO₃ in the charge.

Saleable lithium is delivered lithium × leach yield × purification yield × acceptance, for each route that is in service. With both routes off it is zero.

## Droplets and dust

$$v=\frac{(\rho_m-\rho_s)\,g\,d^2}{18\mu}(1-\phi)^{4.65},\qquad d=d_0(1+60\,\phi)$$

Droplets start at 230 µm and grow with loading by an assumed coalescence law. A fine tail of 1.5 g alloy per kg slag never settles. Mechanical carry-over scales with gas velocity to the power 0.8 and falls to 35% for pelletised feed.

## Slag properties

| Property | Basis | Limit |
|---|---|---|
| Viscosity | Urbain three-group model, Roscoe-Einstein correction for solids | MnO, FeO and Li₂O lumped as modifiers |
| Liquidus | Screening polynomial for CaO-SiO₂-Al₂O₃-Li₂O-MnO-MgO | Not a phase diagram |
| Density | Additive molar volumes near 1500 °C | ± several % |
| Foam index | $\Sigma=115\,\mu/(\sigma^{1/2}\rho)$ | Trend only |
| MgO uptake | Logistic fit to the 2 h tests in US 11,661,638 against $R=(\text{CaO}+2\,\text{Li}_2\text{O}+0.4\,\text{MnO})/\text{SiO}_2$ | 10 points used in the fit. Six later points from US 12,438,209 fall within 1.6 wt% on average |

## Pretreatment before the furnace

Two optional steps change the feed. Early lithium recovery takes out a share $e_{Li}$ of the lithium as Li₂CO₃, with its carbonate carbon. Graphite removal takes out a share $e_C$ of the carbon. The rest is renormalised, so nothing is lost:

$$m_{left}=100-e_{Li}\,a_{Li}\frac{M_{Li_2CO_3}}{2M_{Li}}-e_C\,a_C,\qquad a'_j=\frac{100\,(a_j-\Delta_j)}{m_{left}}$$

The oxide state of the feed is assumed unchanged. In practice, thermal lithium recovery also reduces part of the Ni and Co oxides, which this release does not represent. The cost ledger charges the extra black mass bought per tonne smelted and the cost of each step.

## Recovery against legal targets

$$\text{chain}_e=\text{share to alloy}_e\times\text{downstream yield}_e$$

For lithium it is saleable lithium over lithium in the lot. Losses in dismantling and shredding are not included, so the result is an upper bound.

## Heat losses and lining

Each wall is solved implicitly as conduction through five working-lining nodes, two backing nodes and the shell:

$$C_i\frac{dT_i}{dt}=G_{i-1}(T_{i-1}-T_i)-G_i(T_i-T_{i+1}),\qquad \frac{1}{G_{cool}}=\frac{L}{2kA}+\frac{1}{h_cA}$$

Slag film at the sidewall (natural convection):

$$Nu=0.18\,Ra^{1/3},\qquad Ra=\frac{g\beta\Delta T\rho^2C_pL^3}{\mu k}$$

Freeze lining, moving with the heat balance at its face:

$$\rho_z L_f A\frac{d\delta}{dt}=\frac{T_{fz}-T_w}{\delta/(k_zA)+1/G_h}-h_wA_w(T_s-T_{fz})$$

Radiation from the open bath to roof and upper wall, and to openings:

$$Q_{r}=\varepsilon\sigma A_b(1-0.85\,c)\left(T_s^4-T_r^4\right),\qquad Q_{open}=f_o\sigma A_b(1-0.5\,c)\left(T_s^4-330^4\right)$$

$c$ is the fraction of bath covered by charge. Of the arc power, 80% enters the bath in the DC case. Of the rest, 62% goes to the roof and wall and 38% returns to the bath.

Refractory dissolution where no freeze lining protects the brick:

$$\dot m_{w}=k_w\,a\,\frac{(\text{MgO}_{sat}(R)-\text{MgO})^+}{100}\,\rho_sA_{sw}\,e^{-\delta/\delta_0}\exp\left[-20000\left(\frac1T-\frac1{1723}\right)\right]s$$

$\delta_0$ is 4 mm: a thicker freeze lining stops the attack.

## Estimation

$$\min_z\ \|z-\hat z\|^2_{P_0^{-1}}+\sum_{k}\|y_k-h(x_k)\|^2_{R^{-1}},\qquad z=[\Delta T_0,\ \ln\theta_{loss},\ \ln\theta_C]$$

The window is five intervals of 10 min. States follow the engine exactly, so conservation is a hard constraint. Cooling duty and carbon in the gas keep heat loss and feed carbon separately observable. Late assays adjust the kinetic factor inside the window and are archived when older.

## Learned correction

A ridge regression on six features predicts the unmodelled heat loss. It is bounded at ±15% of power and multiplied by a trust factor $g\in[0,1]$ from the Mahalanobis distance to the training cloud. $g=0$ when the case is out of domain, expired, unsupported or missing a feature.

## Predictive control

$$\min_u\ \sum_i\left[\frac{\text{cost}_i-\text{revenue}_i}{C_{ref}}+w_T\left(\frac{T_i-T^*}{20}\right)^2+\|\Delta u_i\|^2_R+w_E\frac{E_i}{E_{ref}}+\rho\,(\epsilon_i+2\epsilon_i^2)\right]+V_N$$

Forty-three sequences of power, oxygen and flux are rolled out over six blocks of 10 min in three uncertainty cases. A sequence counts as feasible only if all three cases meet every hard limit with its back-off. The first move is then re-simulated at half the time step by a separate validator. No feasible sequence means a null proposal.

Hard limits: bath ceiling, slag superheat, alloy superheat, roof temperature, gas flow, bath level and char bank. Their values are software-fixture values and need site approval.

## Assumptions that matter most

1. Constant activity coefficients and heat capacities.
2. One slag, one alloy and one charge region, each well mixed. No bath flow field.
3. Fluorine and lithium speciation in the off-gas is limited to HF, Li, LiF and LiCl.
4. Shell cooling, openings, air ingress and electrode consumption are typical values.
5. Downstream leach and purification yields are inputs, not a model.
6. LFP and LMO feeds run as screening only, and control advice is withheld for them.
7. All prices are illustrative.
8. Phosphorus partition is set by hand on one published heat. The P₂O₅ activity is 10⁻⁶ of the handbook-based value and the slag-carbon rate is near zero.
9. Mn in the alloy depends on the oxygen potential of the bath. Between 10⁻⁹ and 10⁻¹² atm the same constants give 0.1 and 3 to 4 wt%.
