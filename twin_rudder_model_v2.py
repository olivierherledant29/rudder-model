import math
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Helpers
# -----------------------------
def deg2rad(x):
    return math.radians(x)

def clip(x, lo, hi):
    return max(lo, min(hi, x))

def half_ellipse_area(c_root, span):
    return math.pi * c_root * span / 4.0

def mean_chord_half_ellipse(c_root):
    return math.pi * c_root / 4.0

def finite_wing_cl_alpha(ar, e=0.95):
    a0 = 2.0 * math.pi
    if ar <= 1e-9:
        return 0.0
    return a0 / (1.0 + a0 / (math.pi * e * ar))

def rudder_coefficients(alpha_rad, ar, cd0=0.008, e=0.95, alpha_stall_deg=12.0):
    alpha_lim = deg2rad(alpha_stall_deg)
    alpha_eff = clip(alpha_rad, -alpha_lim, alpha_lim)
    cla = finite_wing_cl_alpha(ar, e=e)
    cl = cla * alpha_eff
    cdi = (cl ** 2) / (math.pi * e * max(ar, 1e-9))
    cd = cd0 + cdi
    return cl, cd, cla, alpha_eff

def immersion_fraction_windward(heel_deg, heel_min_deg, heel_max_deg):
    if heel_deg <= heel_min_deg:
        return 1.0
    if heel_deg >= heel_max_deg:
        return 0.0
    s = math.sin(deg2rad(heel_deg))
    smin = math.sin(deg2rad(heel_min_deg))
    smax = math.sin(deg2rad(heel_max_deg))
    if abs(smax - smin) < 1e-12:
        return 0.0
    return clip(1.0 - (s - smin) / (smax - smin), 0.0, 1.0)

def rudder_length_from_geometry(d_sep, heel_min_deg, heel_max_deg):
    return d_sep * (math.sin(deg2rad(heel_max_deg)) - math.sin(deg2rad(heel_min_deg)))

def normalize(v):
    n = math.sqrt(sum(x*x for x in v))
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return tuple(x / n for x in v)

def cross(a, b):
    return (
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0],
    )

def rotate_point(y, z, heel_deg):
    th = deg2rad(heel_deg)
    yr = y * math.cos(th) - z * math.sin(th)
    zr = y * math.sin(th) + z * math.cos(th)
    return yr, zr

def force_components_3d(q, area, cl, cd, leeway_deg, dihedral_deg):
    beta = deg2rad(leeway_deg)
    lam = deg2rad(dihedral_deg)
    e_drag = normalize((-math.cos(beta), -math.sin(beta), 0.0))
    span_axis = normalize((0.0, math.sin(lam), math.cos(lam)))
    e_lift = normalize(cross(e_drag, span_axis))

    lift = q * area * cl
    drag = q * area * cd

    fx = drag * e_drag[0] + lift * e_lift[0]
    fy = drag * e_drag[1] + lift * e_lift[1]
    fz = drag * e_drag[2] + lift * e_lift[2]
    return lift, drag, fx, fy, fz

def compute_model(
    toe_in, rudder_mean, leeway, heel, diedre_rudder_angle,
    heel_min, heel_max, d_sep, c_root, speed_kn, rho, cd0, e, alpha_stall
):
    L_rudder = rudder_length_from_geometry(d_sep, heel_min, heel_max)

    # Tribord amure imposé:
    # - babord = sous le vent, toujours immergé à 100 %
    # - tribord = au vent, immersion variable
    f_port = 1.0
    f_stbd = immersion_fraction_windward(heel, heel_min, heel_max)

    span_port = L_rudder * f_port
    span_stbd = L_rudder * f_stbd

    S_port = half_ellipse_area(c_root, span_port)
    S_stbd = half_ellipse_area(c_root, span_stbd)

    c_mean = mean_chord_half_ellipse(c_root)
    AR_port = span_port / c_mean if c_mean > 0 else 0.0
    AR_stbd = span_stbd / c_mean if c_mean > 1e-12 else 0.0

    # Toe-in = offset antisymétrique en lacet
    psi_port_deg = rudder_mean + 0.5 * toe_in
    psi_stbd_deg = rudder_mean - 0.5 * toe_in

    alpha_port_deg = psi_port_deg - leeway
    alpha_stbd_deg = psi_stbd_deg - leeway

    # Dièdre total entre axes
    gamma_port_deg = +0.5 * diedre_rudder_angle
    gamma_stbd_deg = -0.5 * diedre_rudder_angle

    alpha_port = deg2rad(alpha_port_deg)
    alpha_stbd = deg2rad(alpha_stbd_deg)

    cl_port, cd_port, _, alpha_port_eff = rudder_coefficients(
        alpha_port, AR_port, cd0=cd0, e=e, alpha_stall_deg=alpha_stall
    )
    cl_stbd, cd_stbd, _, alpha_stbd_eff = rudder_coefficients(
        alpha_stbd, max(AR_stbd, 1e-6), cd0=cd0, e=e, alpha_stall_deg=alpha_stall
    )

    if span_stbd <= 1e-9 or S_stbd <= 1e-9:
        cl_stbd = 0.0
        cd_stbd = 0.0

    speed_ms = speed_kn * 0.514444
    q = 0.5 * rho * speed_ms ** 2

    L_port, D_port, Fx_port, Fy_port, Fz_port = force_components_3d(
        q, S_port, cl_port, cd_port, leeway, gamma_port_deg
    )
    L_stbd, D_stbd, Fx_stbd, Fy_stbd, Fz_stbd = force_components_3d(
        q, S_stbd, cl_stbd, cd_stbd, leeway, gamma_stbd_deg
    )

    return {
        "L_rudder": L_rudder,
        "f_port": f_port,
        "f_stbd": f_stbd,
        "span_port": span_port,
        "span_stbd": span_stbd,
        "S_port": S_port,
        "S_stbd": S_stbd,
        "AR_port": AR_port,
        "AR_stbd": AR_stbd,
        "psi_port_deg": psi_port_deg,
        "psi_stbd_deg": psi_stbd_deg,
        "alpha_port_eff_deg": math.degrees(alpha_port_eff),
        "alpha_stbd_eff_deg": math.degrees(alpha_stbd_eff) if span_stbd > 1e-9 else 0.0,
        "gamma_port_deg": gamma_port_deg,
        "gamma_stbd_deg": gamma_stbd_deg,
        "cl_port": cl_port,
        "cd_port": cd_port,
        "cl_stbd": cl_stbd,
        "cd_stbd": cd_stbd,
        "L_port": L_port,
        "D_port": D_port,
        "Fx_port": Fx_port,
        "Fy_port": Fy_port,
        "Fz_port": Fz_port,
        "L_stbd": L_stbd,
        "D_stbd": D_stbd,
        "Fx_stbd": Fx_stbd,
        "Fy_stbd": Fy_stbd,
        "Fz_stbd": Fz_stbd,
        "Fx_sum": Fx_port + Fx_stbd,
        "Fy_sum": Fy_port + Fy_stbd,
        "Fz_sum": Fz_port + Fz_stbd,
        "L_sum": L_port + L_stbd,
        "D_sum": D_port + D_stbd,
    }

def solve_rudder_mean_for_target_Fy(
    toe_in, target_Fy,
    leeway, heel, diedre_rudder_angle, heel_min, heel_max, d_sep, c_root,
    speed_kn, rho, cd0, e, alpha_stall,
    rudder_min=-10.0, rudder_max=10.0
):
    grid = [rudder_min + i * (rudder_max - rudder_min) / 200.0 for i in range(201)]
    vals = []
    for rm in grid:
        res = compute_model(
            toe_in, rm, leeway, heel, diedre_rudder_angle,
            heel_min, heel_max, d_sep, c_root, speed_kn, rho, cd0, e, alpha_stall
        )
        vals.append((rm, res["Fy_sum"], res))

    best_rm, best_fy, best_res = min(vals, key=lambda t: abs(t[1] - target_Fy))

    if abs(best_fy - target_Fy) < 1e-3:
        return best_rm, best_res, True

    bracket = None
    for i in range(len(vals) - 1):
        r1, fy1, _ = vals[i]
        r2, fy2, _ = vals[i + 1]
        if (fy1 - target_Fy) == 0:
            return r1, vals[i][2], True
        if (fy1 - target_Fy) * (fy2 - target_Fy) <= 0:
            bracket = (r1, r2)
            break

    if bracket is None:
        return best_rm, best_res, False

    lo, hi = bracket
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        res_lo = compute_model(
            toe_in, lo, leeway, heel, diedre_rudder_angle,
            heel_min, heel_max, d_sep, c_root, speed_kn, rho, cd0, e, alpha_stall
        )
        res_mid = compute_model(
            toe_in, mid, leeway, heel, diedre_rudder_angle,
            heel_min, heel_max, d_sep, c_root, speed_kn, rho, cd0, e, alpha_stall
        )
        if abs(res_mid["Fy_sum"] - target_Fy) < 1e-3:
            return mid, res_mid, True
        if (res_lo["Fy_sum"] - target_Fy) * (res_mid["Fy_sum"] - target_Fy) <= 0:
            hi = mid
        else:
            lo = mid

    rm = 0.5 * (lo + hi)
    res = compute_model(
        toe_in, rm, leeway, heel, diedre_rudder_angle,
        heel_min, heel_max, d_sep, c_root, speed_kn, rho, cd0, e, alpha_stall
    )
    return rm, res, True

def rear_view_plot(
    d_sep, L_rudder, frac_wind,
    gamma_port_deg, gamma_stbd_deg,
    Fy_port, Fz_port, Fy_stbd, Fz_stbd,
    Fx_port, Fx_stbd, heel_deg
):
    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    y_port_top_b = -d_sep / 2.0
    y_stbd_top_b = +d_sep / 2.0
    z_top_b = 0.0

    g_port = deg2rad(gamma_port_deg)
    g_stbd = deg2rad(gamma_stbd_deg)

    dy_port = -math.sin(g_port)
    dz_port = -math.cos(g_port)
    dy_stbd = -math.sin(g_stbd)
    dz_stbd = -math.cos(g_stbd)

    y_port_top, z_port_top = rotate_point(y_port_top_b, z_top_b, heel_deg)
    y_stbd_top, z_stbd_top = rotate_point(y_stbd_top_b, z_top_b, heel_deg)

    transom_l_b = (-d_sep / 2.0 - 0.6, 0.0)
    transom_r_b = (+d_sep / 2.0 + 0.6, 0.0)
    transom_l = rotate_point(*transom_l_b, heel_deg)
    transom_r = rotate_point(*transom_r_b, heel_deg)
    ax.plot([transom_l[0], transom_r[0]], [transom_l[1], transom_r[1]], color="black", linewidth=3)

    y_port_end_b = y_port_top_b + L_rudder * dy_port
    z_port_end_b = z_top_b + L_rudder * dz_port
    y_stbd_end_b = y_stbd_top_b + L_rudder * dy_stbd
    z_stbd_end_b = z_top_b + L_rudder * dz_stbd

    y_port_end, z_port_end = rotate_point(y_port_end_b, z_port_end_b, heel_deg)
    y_stbd_end, z_stbd_end = rotate_point(y_stbd_end_b, z_stbd_end_b, heel_deg)

    ax.plot([y_port_top, y_port_end], [z_port_top, z_port_end], linestyle="--", color="red", linewidth=1.5, alpha=0.6)
    ax.plot([y_stbd_top, y_stbd_end], [z_stbd_top, z_stbd_end], linestyle="--", color="green", linewidth=1.5, alpha=0.6)

    L_port_imm = L_rudder
    L_stbd_imm = L_rudder * frac_wind

    y_port_imm_b = y_port_top_b + L_port_imm * dy_port
    z_port_imm_b = z_top_b + L_port_imm * dz_port
    y_stbd_imm_b = y_stbd_top_b + L_stbd_imm * dy_stbd
    z_stbd_imm_b = z_top_b + L_stbd_imm * dz_stbd

    y_port_imm, z_port_imm = rotate_point(y_port_imm_b, z_port_imm_b, heel_deg)
    y_stbd_imm, z_stbd_imm = rotate_point(y_stbd_imm_b, z_stbd_imm_b, heel_deg)

    ax.plot([y_port_top, y_port_imm], [z_port_top, z_port_imm], color="red", linewidth=4)
    ax.plot([y_stbd_top, y_stbd_imm], [z_stbd_top, z_stbd_imm], color="green", linewidth=4)

    ax.axhline(0.0, color="deepskyblue", linewidth=1.2)

    y_port_mid_b = y_port_top_b + 0.5 * L_port_imm * dy_port
    z_port_mid_b = z_top_b + 0.5 * L_port_imm * dz_port
    y_stbd_mid_b = y_stbd_top_b + 0.5 * L_stbd_imm * dy_stbd
    z_stbd_mid_b = z_top_b + 0.5 * L_stbd_imm * dz_stbd

    y_port_mid, z_port_mid = rotate_point(y_port_mid_b, z_port_mid_b, heel_deg)
    y_stbd_mid, z_stbd_mid = rotate_point(y_stbd_mid_b, z_stbd_mid_b, heel_deg)

    force_scale = 1.0 / max(1.0, abs(Fy_port), abs(Fz_port), abs(Fy_stbd), abs(Fz_stbd))
    visual_scale = 0.9 * max(L_rudder, 0.1) * force_scale
    arrow_hw = 0.08 * max(L_rudder, 0.1)
    arrow_hl = 0.12 * max(L_rudder, 0.1)

    ax.arrow(y_port_mid, z_port_mid, Fy_port * visual_scale, 0.0,
             length_includes_head=True, head_width=arrow_hw, head_length=arrow_hl, color="red")
    ax.arrow(y_stbd_mid, z_stbd_mid, Fy_stbd * visual_scale, 0.0,
             length_includes_head=True, head_width=arrow_hw, head_length=arrow_hl, color="green")
    ax.arrow(y_port_mid, z_port_mid, 0.0, Fz_port * visual_scale,
             length_includes_head=True, head_width=arrow_hw, head_length=arrow_hl, color="red", alpha=0.85)
    ax.arrow(y_stbd_mid, z_stbd_mid, 0.0, Fz_stbd * visual_scale,
             length_includes_head=True, head_width=arrow_hw, head_length=arrow_hl, color="green", alpha=0.85)

    ax.text(y_port_top, z_port_top + 0.12 * max(L_rudder, 0.1), "Babord", color="red", ha="center", fontweight="bold")
    ax.text(y_stbd_top, z_stbd_top + 0.12 * max(L_rudder, 0.1), "Tribord", color="green", ha="center", fontweight="bold")

    ax.text(y_port_mid - 0.05 * d_sep, z_port_mid - 0.22 * max(L_rudder, 0.1),
            f"Fy={Fy_port:,.0f} N\nFz={Fz_port:,.0f} N\nFx={Fx_port:,.0f} N",
            color="red", ha="center", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="red", alpha=0.85))
    ax.text(y_stbd_mid + 0.05 * d_sep, z_stbd_mid - 0.22 * max(L_rudder, 0.1),
            f"Fy={Fy_stbd:,.0f} N\nFz={Fz_stbd:,.0f} N\nFx={Fx_stbd:,.0f} N",
            color="green", ha="center", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="green", alpha=0.85))

    ax.text(0.0, -1.13 * max(L_rudder, 0.1),
            f"Gîte = {heel_deg:.1f}°   |   Waterline fixe z = 0",
            color="deepskyblue", ha="center", fontsize=11)

    ax.set_xlabel("y = tribord +")
    ax.set_ylabel("z = haut +")
    ax.set_title("Vue arrière : bateau tourné avec la gîte, waterline horizontale")
    ax.set_aspect("equal", adjustable="box")
    y_margin = max(0.8, 0.35 * d_sep + 0.35 * L_rudder)
    z_margin = max(0.6, 0.25 * L_rudder)
    ax.set_xlim(-d_sep / 2 - y_margin, d_sep / 2 + y_margin)
    ax.set_ylim(-L_rudder - z_margin, z_margin)
    ax.grid(True, alpha=0.3)

    return fig

# -----------------------------
# Styling
# -----------------------------
st.set_page_config(page_title="Twin Rudder – modèle 1er ordre", layout="wide")
st.markdown("""
<style>
.port-label {color: #d62728; font-weight: 700;}
.stbd-label {color: #2ca02c; font-weight: 700;}
.sum-label {color: #18a0fb; font-weight: 700;}
.big-table table {font-size: 15px; width: 100%;}
.big-table th {font-size: 15px; padding: 8px 14px; white-space: nowrap;}
.big-table td {font-size: 15px; padding: 8px 14px; white-space: nowrap;}
</style>
""", unsafe_allow_html=True)

st.title("Twin rudder d'un monocoque – modèle physique simple (1er ordre)")

st.markdown("""
Hypothèses retenues :
- profils **symétriques type NACA 0012** ;
- pente 2D de base \(a_0 \approx 2\pi\) rad\(^{-1}\), corrigée en **surface finie** ;
- traînée \(C_D = C_{D0} + C_{Di}\) avec \(C_{Di} = C_L^2 / (\pi e AR)\) ;
- pas d'interaction explicite entre safrans, pas de ventilation/cavitation ;
- **tribord amure imposé** : le safran **tribord** est le safran **au vent** ;
- gîte positive = rotation **sens trigo vue de l'arrière**.
""")

with st.sidebar:
    st.header("Entrées")

    st.subheader("Cinématique / assiette")
    toe_in = st.slider("Toe-in total [deg]", -7.0, 7.0, 0.0, 0.1)
    rudder_mean = st.slider("Rudder angle moyen [deg]", -10.0, 10.0, 0.0, 0.1)
    leeway = st.slider("Leeway / dérive [deg]", -7.0, 7.0, 0.0, 0.1)
    heel = st.slider("Heel / gîte [deg]", 0.0, 25.0, 15.0, 0.1)
    diedre_rudder_angle = st.slider("Dièdre total entre axes [deg]", 0.0, 30.0, 0.0, 0.1)

    heel_min = st.number_input("heel_min [deg]", min_value=0.0, max_value=25.0, value=6.0, step=0.5)
    heel_max = st.number_input("heel_max [deg]", min_value=0.0, max_value=40.0, value=25.0, step=0.5)

    st.subheader("Géométrie")
    d_sep = st.number_input("Distance entre têtes de safrans d_safran [m]", min_value=0.1, value=4.0, step=0.1)
    c_root = st.number_input("Corde à l'emplanture [m]", min_value=0.05, value=0.40, step=0.01)

    st.subheader("Hydrodynamique")
    speed_kn = st.number_input("Vitesse bateau [kn]", min_value=0.1, value=8.0, step=0.1)
    rho = st.number_input("Densité eau [kg/m³]", min_value=900.0, max_value=1100.0, value=1025.0, step=1.0)
    cd0 = st.number_input("CD0 profil", min_value=0.001, max_value=0.050, value=0.008, step=0.001, format="%.3f")
    e = st.slider("Facteur d'efficacité e", 0.50, 1.00, 0.95, 0.01)
    alpha_stall = st.slider("Limite linéaire |alpha| [deg]", 6.0, 20.0, 12.0, 0.5)

if heel_max <= heel_min:
    st.error("Il faut heel_max > heel_min.")
    st.stop()

# -----------------------------
# Reference configuration
# -----------------------------
res = compute_model(
    toe_in, rudder_mean, leeway, heel, diedre_rudder_angle,
    heel_min, heel_max, d_sep, c_root, speed_kn, rho, cd0, e, alpha_stall
)

# -----------------------------
# Summary
# -----------------------------
st.subheader("Résultats")

a1, a2, a3 = st.columns(3)
with a1:
    st.markdown('<div class="port-label">Babord (sous le vent)</div>', unsafe_allow_html=True)
    st.metric("Immersion [%]", f"{100.0 * res['f_port']:.1f}")
    st.metric("Fy [N]", f"{res['Fy_port']:,.0f}")
    st.metric("Fz [N]", f"{res['Fz_port']:,.0f}")
    st.metric("Fx [N]", f"{res['Fx_port']:,.0f}")

with a2:
    st.markdown('<div class="stbd-label">Tribord (au vent)</div>', unsafe_allow_html=True)
    st.metric("Immersion [%]", f"{100.0 * res['f_stbd']:.1f}")
    st.metric("Fy [N]", f"{res['Fy_stbd']:,.0f}")
    st.metric("Fz [N]", f"{res['Fz_stbd']:,.0f}")
    st.metric("Fx [N]", f"{res['Fx_stbd']:,.0f}")

with a3:
    st.markdown('<div class="sum-label">Somme des deux</div>', unsafe_allow_html=True)
    st.metric("Longueur safran L [m]", f"{res['L_rudder']:.3f}")
    st.metric("Fy total [N]", f"{res['Fy_sum']:,.0f}")
    st.metric("Fz total [N]", f"{res['Fz_sum']:,.0f}")
    st.metric("Fx total [N]", f"{res['Fx_sum']:,.0f}")

b1, b2, b3 = st.columns(3)
with b1:
    st.metric("Surface babord immergée [m²]", f"{res['S_port']:.3f}")
with b2:
    st.metric("Surface tribord immergée [m²]", f"{res['S_stbd']:.3f}")
with b3:
    st.metric("Lift / Drag totaux [N]", f"{res['L_sum']:,.0f} / {res['D_sum']:,.0f}")

# -----------------------------
# Detail table
# -----------------------------
st.subheader("Détail par safran")

df = pd.DataFrame([
    {
        "Safran": "Babord (sous le vent)",
        "Immersion [%]": 100.0 * res["f_port"],
        "Span immergé [m]": res["span_port"],
        "Surface immergée [m²]": res["S_port"],
        "AR effectif [-]": res["AR_port"],
        "Rudder angle ψ [deg]": res["psi_port_deg"],
        "Alpha effectif [deg]": res["alpha_port_eff_deg"],
        "Dièdre axe [deg]": res["gamma_port_deg"],
        "CL [-]": res["cl_port"],
        "CD [-]": res["cd_port"],
        "Lift [N]": res["L_port"],
        "Drag [N]": res["D_port"],
        "Fx [N]": res["Fx_port"],
        "Fy [N]": res["Fy_port"],
        "Fz [N]": res["Fz_port"],
    },
    {
        "Safran": "Tribord (au vent)",
        "Immersion [%]": 100.0 * res["f_stbd"],
        "Span immergé [m]": res["span_stbd"],
        "Surface immergée [m²]": res["S_stbd"],
        "AR effectif [-]": res["AR_stbd"],
        "Rudder angle ψ [deg]": res["psi_stbd_deg"],
        "Alpha effectif [deg]": res["alpha_stbd_eff_deg"],
        "Dièdre axe [deg]": res["gamma_stbd_deg"],
        "CL [-]": res["cl_stbd"],
        "CD [-]": res["cd_stbd"],
        "Lift [N]": res["L_stbd"],
        "Drag [N]": res["D_stbd"],
        "Fx [N]": res["Fx_stbd"],
        "Fy [N]": res["Fy_stbd"],
        "Fz [N]": res["Fz_stbd"],
    },
    {
        "Safran": "Somme",
        "Immersion [%]": None,
        "Span immergé [m]": None,
        "Surface immergée [m²]": res["S_port"] + res["S_stbd"],
        "AR effectif [-]": None,
        "Rudder angle ψ [deg]": None,
        "Alpha effectif [deg]": None,
        "Dièdre axe [deg]": None,
        "CL [-]": None,
        "CD [-]": None,
        "Lift [N]": res["L_sum"],
        "Drag [N]": res["D_sum"],
        "Fx [N]": res["Fx_sum"],
        "Fy [N]": res["Fy_sum"],
        "Fz [N]": res["Fz_sum"],
    },
])

def highlight_rows(row):
    if "Babord" in str(row["Safran"]):
        return ['background-color: rgba(214,39,40,0.12); color: #b22222; font-weight: 600;'] * len(row)
    if "Tribord" in str(row["Safran"]):
        return ['background-color: rgba(44,160,44,0.12); color: #1f7a1f; font-weight: 600;'] * len(row)
    return ['background-color: rgba(24,160,251,0.14); color: #0b6fa4; font-weight: 700;'] * len(row)

fmt = {
    "Immersion [%]": "{:.1f}",
    "Span immergé [m]": "{:.3f}",
    "Surface immergée [m²]": "{:.3f}",
    "AR effectif [-]": "{:.3f}",
    "Rudder angle ψ [deg]": "{:.2f}",
    "Alpha effectif [deg]": "{:.2f}",
    "Dièdre axe [deg]": "{:.2f}",
    "CL [-]": "{:.4f}",
    "CD [-]": "{:.4f}",
    "Lift [N]": "{:,.0f}",
    "Drag [N]": "{:,.0f}",
    "Fx [N]": "{:,.0f}",
    "Fy [N]": "{:,.0f}",
    "Fz [N]": "{:,.0f}",
}

st.markdown('<div class="big-table">', unsafe_allow_html=True)
st.dataframe(
    df.style.apply(highlight_rows, axis=1).format(fmt),
    use_container_width=True,
    height=210,
)
st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# Rear view
# -----------------------------
st.subheader("Vue arrière")
fig = rear_view_plot(
    d_sep=d_sep,
    L_rudder=res["L_rudder"],
    frac_wind=res["f_stbd"],
    gamma_port_deg=res["gamma_port_deg"],
    gamma_stbd_deg=res["gamma_stbd_deg"],
    Fy_port=res["Fy_port"],
    Fz_port=res["Fz_port"],
    Fy_stbd=res["Fy_stbd"],
    Fz_stbd=res["Fz_stbd"],
    Fx_port=res["Fx_port"],
    Fx_stbd=res["Fx_stbd"],
    heel_deg=heel,
)
st.pyplot(fig, use_container_width=True)

# -----------------------------
# Sweep drag vs toe-in at constant Fy
# -----------------------------
st.subheader("Drag total vs toe-in à Fy total constant")

toe_sweep = [toe_in - 3.0 + i * 0.1 for i in range(61)]
target_Fy = res["Fy_sum"]

sweep_rows = []
for toe_i in toe_sweep:
    rm_sol, res_sol, converged = solve_rudder_mean_for_target_Fy(
        toe_i, target_Fy,
        leeway, heel, diedre_rudder_angle, heel_min, heel_max, d_sep, c_root,
        speed_kn, rho, cd0, e, alpha_stall,
        rudder_min=-10.0, rudder_max=10.0
    )
    sweep_rows.append({
        "toe_in_deg": toe_i,
        "rudder_mean_adjusted_deg": rm_sol,
        "Fy_total_N": res_sol["Fy_sum"],
        "Fy_error_N": res_sol["Fy_sum"] - target_Fy,
        "Drag_total_N": res_sol["D_sum"],
        "Drag_port_N": res_sol["D_port"],
        "Drag_stbd_N": res_sol["D_stbd"],
        "Fx_total_N": res_sol["Fx_sum"],
        "solved": converged,
        "is_reference": abs(toe_i - toe_in) < 1e-9,
    })

sweep_df = pd.DataFrame(sweep_rows)

fig2, ax2 = plt.subplots(figsize=(8.8, 5.0))
ok = sweep_df["solved"] == True
nok = sweep_df["solved"] == False

ax2.plot(
    sweep_df.loc[ok, "toe_in_deg"],
    sweep_df.loc[ok, "Drag_total_N"],
    linewidth=2.5,
    color="deepskyblue",
    label="Drag total"
)

ax2.plot(
    sweep_df.loc[ok, "toe_in_deg"],
    sweep_df.loc[ok, "Drag_port_N"],
    linewidth=2,
    color="red",
    label="Drag babord"
)

ax2.plot(
    sweep_df.loc[ok, "toe_in_deg"],
    sweep_df.loc[ok, "Drag_stbd_N"],
    linewidth=2,
    color="green",
    label="Drag tribord"
)

if nok.any():
    ax2.scatter(
        sweep_df.loc[nok, "toe_in_deg"],
        sweep_df.loc[nok, "Drag_total_N"],
        marker="x",
        s=50,
        color="black",
        label="Fy cible non atteignable"
    )

ref_row = sweep_df.loc[sweep_df["is_reference"]].iloc[0]
ax2.scatter(
    [ref_row["toe_in_deg"]],
    [ref_row["Drag_total_N"]],
    s=90,
    color="navy",
    label="Référence"
)

ax2.set_xlabel("Toe-in [deg]")
ax2.set_ylabel("Drag [N]")
ax2.set_title(
    "Balayage toe-in ±3° autour de la valeur choisie\n"
    "avec ajustement du rudder angle pour conserver Fy total"
)
ax2.grid(True, alpha=0.3)
ax2.legend()
st.pyplot(fig2, use_container_width=True)

st.markdown(
    f"""
**Référence fixée** : toe-in = **{toe_in:.2f}°**, rudder angle = **{rudder_mean:.2f}°**,  
Fy total cible = **{target_Fy:,.0f} N**.
"""
)

display_df = sweep_df.copy()
display_df["ΔDrag vs ref [N]"] = display_df["Drag_total_N"] - float(ref_row["Drag_total_N"])
display_df["Δrudder angle [deg]"] = display_df["rudder_mean_adjusted_deg"] - rudder_mean

fmt2 = {
    "toe_in_deg": "{:.2f}",
    "rudder_mean_adjusted_deg": "{:.3f}",
    "Δrudder angle [deg]": "{:.3f}",
    "Fy_total_N": "{:,.0f}",
    "Fy_error_N": "{:,.2f}",
    "Drag_total_N": "{:,.0f}",
    "Drag_port_N": "{:,.0f}",
    "Drag_stbd_N": "{:,.0f}",
    "ΔDrag vs ref [N]": "{:,.0f}",
    "Fx_total_N": "{:,.0f}",
}

st.dataframe(
    display_df[[
        "toe_in_deg",
        "rudder_mean_adjusted_deg",
        "Δrudder angle [deg]",
        "Fy_total_N",
        "Fy_error_N",
        "Drag_total_N",
        "Drag_port_N",
        "Drag_stbd_N",
        "ΔDrag vs ref [N]",
        "Fx_total_N",
        "solved"
    ]].style.format(fmt2),
    use_container_width=True,
    height=260,
)

# -----------------------------
# Equations
# -----------------------------
st.subheader("Équations du modèle")
st.latex(r"L = d_{\rm safran}\,\left[\sin(\mathrm{heel}_{\max}) - \sin(\mathrm{heel}_{\min})\right]")
st.latex(r"f_{\rm tribord} = \mathrm{clip}\!\left(1 - \frac{\sin(\mathrm{heel}) - \sin(\mathrm{heel}_{\min})}{\sin(\mathrm{heel}_{\max}) - \sin(\mathrm{heel}_{\min})},\,0,\,1\right)")
st.latex(r"c(y) = c_{\rm root}\sqrt{1 - (y/L)^2}, \qquad S = \frac{\pi}{4} c_{\rm root} L")
st.latex(r"a = \frac{2\pi}{1 + \dfrac{2\pi}{\pi e AR}}, \qquad C_L = a \alpha")
st.latex(r"C_D = C_{D0} + \frac{C_L^2}{\pi e AR}")
st.latex(r"\vec e_D = (-\cos\beta,\,-\sin\beta,\,0), \qquad \vec s = (0,\,\sin\lambda,\,\cos\lambda)")
st.latex(r"\vec e_L = \frac{\vec e_D \times \vec s}{\|\vec e_D \times \vec s\|}, \qquad \vec F = qS\,(C_D\vec e_D + C_L\vec e_L)")

with st.expander("Conventions"):
    st.markdown("""
- \(+x\) vers l'avant, \(+y\) vers tribord, \(+z\) vers le haut.
- **Tribord amure imposé** : tribord = safran au vent, babord = safran sous le vent.
- La **waterline reste horizontale** dans la vue, tandis que la géométrie bateau+safrans tourne avec la gîte.
- Le dièdre agit sur la **direction** de la portance, donc sur le partage entre **Fy** et **Fz**.
- Dans le graphe de balayage, on impose **Fy total constant**, égal à la configuration de référence, et on ajuste le **rudder angle moyen** pour chaque valeur de toe-in.
""")

st.code("streamlit run twin_rudder_model.py", language="bash")