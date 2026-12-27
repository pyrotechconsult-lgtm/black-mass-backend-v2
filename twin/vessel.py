"""Furnace presets, geometry, refractory stack and level inversion."""
from __future__ import annotations
import math
import numpy as np

# conductivity W/(m K), density kg/m3, cp kJ/(kg K), max service C.  Typical textbook values.
REFRACTORIES = {
    "magnesia_chrome": dict(label="Magnesia-chrome brick", k=3.2, rho=3200, cp=1.10, tmax=1750, attack=0.55),
    "magnesia": dict(label="High-purity magnesia brick", k=4.5, rho=3000, cp=1.17, tmax=1800, attack=1.0),
    "magnesia_carbon": dict(label="Magnesia-carbon brick", k=9.0, rho=2950, cp=1.15, tmax=1750, attack=0.7),
    "alumina_chrome": dict(label="Alumina-chrome brick", k=3.0, rho=3300, cp=1.05, tmax=1750, attack=0.8),
    "high_alumina": dict(label="High-alumina brick (85%)", k=2.6, rho=2850, cp=1.08, tmax=1700, attack=2.2),
}
INSULATIONS = {
    "fireclay": dict(label="Fireclay backing brick", k=1.25, rho=2100, cp=1.0),
    "insulating_brick": dict(label="Insulating firebrick (light)", k=0.35, rho=900, cp=1.0),
    "castable": dict(label="Alumina castable", k=1.8, rho=2600, cp=1.0),
    "graphite_ram": dict(label="Graphite ramming mix", k=12.0, rho=1700, cp=1.3),
}
FURNACE_TYPES = {
    "dc_arc": dict(label="DC open-arc (hollow electrode)", eta_el=0.94, arc_bath=0.80, stir=1.25, electrode_kg_mwh=2.2, electrodes=1),
    "ac_arc": dict(label="AC three-electrode arc", eta_el=0.92, arc_bath=0.80, stir=1.10, electrode_kg_mwh=3.2, electrodes=3),
    "ac_brush": dict(label="AC brush-arc / immersed tip", eta_el=0.93, arc_bath=0.92, stir=0.95, electrode_kg_mwh=2.6, electrodes=3),
    "induction": dict(label="Induction (coreless, susceptor)", eta_el=0.80, arc_bath=0.97, stir=1.6, electrode_kg_mwh=0.0, electrodes=0),
}
# diameter and height are INSIDE the working lining (m)
PRESETS = {
    "lab": dict(label="Laboratory DC crucible, 2 L", feed=2.0, power=14.0, d=0.12, h=0.18, tw=0.02, ti=0.10, ts=0.005, roof=0.10, d_el=0.05, heel=0.0, slag_heel=0.0, metal_tap_h=99, slag_tap_h=99, p_max=80),
    "pilot": dict(label="Pilot, 0.3 t/h", feed=300.0, power=470.0, d=1.0, h=1.30, tw=0.23, ti=0.12, ts=0.012, roof=0.22, d_el=0.15, heel=350.0, slag_heel=90.0, metal_tap_h=4, slag_tap_h=2, p_max=900),
    "demo": dict(label="Demonstration, 1 t/h", feed=1000.0, power=1250.0, d=1.8, h=1.90, tw=0.30, ti=0.15, ts=0.016, roof=0.28, d_el=0.25, heel=1800.0, slag_heel=500.0, metal_tap_h=4, slag_tap_h=2, p_max=2500),
    "commercial": dict(label="Commercial, 3 t/h", feed=3000.0, power=3350.0, d=3.0, h=2.40, tw=0.35, ti=0.18, ts=0.020, roof=0.30, d_el=0.35, heel=6500.0, slag_heel=1800.0, metal_tap_h=4, slag_tap_h=2, p_max=6500),
    "large": dict(label="Large commercial, 6 t/h", feed=6000.0, power=6450.0, d=4.2, h=2.80, tw=0.38, ti=0.20, ts=0.025, roof=0.32, d_el=0.45, heel=14000.0, slag_heel=3800.0, metal_tap_h=4, slag_tap_h=2, p_max=12000),
}
RHO_METAL = 7700.0


def areas(d, h):
    a = math.pi * d * d / 4
    return dict(bath=a, side=math.pi * d * h, roof=1.05 * a)


def levels(m_metal, m_slag, m_drop, rho_s, d, foam_h=0.0):
    """Cylindrical volume-depth inversion with droplets displaced in the slag."""
    a = np.pi * np.asarray(d) ** 2 / 4
    zm = np.asarray(m_metal) / RHO_METAL / a
    zs = (np.asarray(m_slag) / np.asarray(rho_s) + np.asarray(m_drop) / RHO_METAL) / a
    return zm, zs, foam_h


def stokes(d_um, mu, rho_s, phi=0.0):
    """Terminal velocity (m/s) with Richardson-Zaki hindrance (1-phi)^4.65. Valid at low Re."""
    d = np.asarray(d_um) * 1e-6
    return (RHO_METAL - rho_s) * 9.81 * d * d / (18 * mu) * (1 - np.clip(phi, 0, .5)) ** 4.65
