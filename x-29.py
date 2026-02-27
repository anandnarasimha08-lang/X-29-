import argparse, sys, math, json
from pathlib import Path
import numpy as np

try:
    import trimesh
except Exception as e:
    print("This script requires 'trimesh'. Install with: pip install trimesh")
    raise

def pca_align(vertices):
    V = vertices - vertices.mean(0)
    C = np.cov(V.T)
    w, U = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1]
    R = U[:, idx]
    X = V @ R
    # if X[:,0].ptp() < X[:,2].ptp():
    if np.ptp(X[:,0]) < np.ptp(X[:,2]):
        X = X[:,[2,1,0]]
        R = R[:,[2,1,0]]
    if X[:,0].mean() < 0:
        X[:,0] *= -1; R[:,0] *= -1
    # spans = [X[:,i].ptp() for i in range(3)]
    spans = [np.ptp(X[:,i]) for i in range(3)]
    y_idx = int(np.argmax(spans))
    if y_idx != 1:
        if y_idx == 0:
            X = X[:,[1,0,2]]
        else:
            X = X[:,[0,2,1]]
    return X, R

def robust_le_te_from_slice(XYZ, nbins=41, clip_frac=0.01):
    X, Y, Z = XYZ.T
    y_min, y_max = np.min(Y), np.max(Y)
    y0 = y_min + clip_frac*(y_max - y_min)
    y1 = y_max - clip_frac*(y_max - y_min)
    bins = np.linspace(y0, y1, nbins)
    yc, xle, xte, zqc = [], [], [], []
    for i in range(nbins-1):
        m = (Y>=bins[i]) & (Y<bins[i+1])
        if m.sum() < 50: continue
        Xi, Zi = X[m], Z[m]
        le = np.percentile(Xi, 2.0)
        te = np.percentile(Xi, 98.0)
        c = te - le
        if c <= 1e-6: continue
        xqc = le + 0.25*c
        idx = np.argsort(np.abs(Xi - xqc))[:200]
        zq = float(np.median(Zi[idx]))
        yc.append(float((bins[i]+bins[i+1])/2.0))
        xle.append(float(le)); xte.append(float(te)); zqc.append(zq)
    yc = np.array(yc); xle = np.array(xle); xte = np.array(xte); zqc = np.array(zqc)
    if np.any(yc<0) and np.any(yc>0):
        keep = yc >= 0
        if keep.sum() > len(yc)//3:
            yc, xle, xte, zqc = yc[keep], xle[keep], xte[keep], zqc[keep]
    order = np.argsort(yc)
    return yc[order], xle[order], xte[order], zqc[order]

def cosine_spacing(a, b, n):
    j = np.arange(n)
    mu = 0.5*(1 - np.cos(np.pi*j/(n-1)))
    return a + (b-a)*mu

def build_vlm_lattice(yc, xle, xte, nx=8, ny=40):
    y_min, y_max = float(yc.min()), float(yc.max())
    y_n = cosine_spacing(y_min, y_max, ny+1)
    xle_i = np.interp(y_n, yc, xle)
    xte_i = np.interp(y_n, yc, xte)
    xsi = cosine_spacing(0.0, 1.0, nx+1)
    panels = []
    for j in range(ny):
        yL, yR = y_n[j], y_n[j+1]
        for i in range(nx):
            xi0, xi1 = xsi[i], xsi[i+1]
            def at(y, xi): 
                xle_y = np.interp(y, yc, xle)
                xte_y = np.interp(y, yc, xte)
                return xle_y + xi*(xte_y - xle_y)
            xbL = at(yL, 0.25); xbR = at(yR, 0.25)
            y_c = 0.5*(yL+yR)
            x_c = at(y_c, 0.75)
            panels.append({"yL": yL, "yR": yR, "xbL": xbL, "xbR": xbR, "xc": x_c, "yc": y_c})
    return panels, y_n

def horseshoe_induced_velocity(P, A, B, gamma=1.0, x_wake=1e6):
    def seg(P,S,E,G):
        r0 = P - S; r1 = P - E; R = E - S
        r0n = np.linalg.norm(r0); r1n = np.linalg.norm(r1); Rn = np.linalg.norm(R)
        if r0n < 1e-9 or r1n < 1e-9 or Rn < 1e-12:
            return np.zeros(3)
        cross = np.cross(r0, r1)
        return G/(4*np.pi) * cross / (np.dot(r0, r1) + r0n*r1n + 1e-12)
    u = np.zeros(3)
    A3 = np.array([A[0], A[1], 0.0]); B3 = np.array([B[0], B[1], 0.0])
    u += seg(P, A3, B3, gamma)
    WLA = np.array([x_wake, A[1], 0.0])
    u += seg(P, A3, WLA, gamma)
    WLB = np.array([x_wake, B[1], 0.0])
    u += seg(P, WLB, B3, gamma)
    return u

def assemble_influence(panels, aoa_deg, Vmag=1.0):
    alpha = math.radians(aoa_deg)
    # Uinf = np.array([math.cos(alpha)*Vmag, 0.0, math.sin(alpha)*Vmag])
    Uinf = np.array([math.cos(alpha), 0.0, -math.sin(alpha)])
    n = np.array([0.0, 0.0, 1.0])
    N = len(panels)
    A = np.zeros((N, N))
    RHS = np.zeros(N)
    # RHS[i] = -np.dot(Uinf, n)           # should be -sin(α)

    # n = np.array([-math.sin(alpha), 0.0, math.cos(alpha)])

    for i, pi in enumerate(panels):
        Pc = np.array([pi["xc"], pi["yc"], 0.0])
        RHS[i] = -np.dot(Uinf, n)
        for j, pj in enumerate(panels):
            A_j = np.array([pj["xbL"], pj["yL"], 0.0])
            B_j = np.array([pj["xbR"], pj["yR"], 0.0])
            vij = horseshoe_induced_velocity(Pc, A_j, B_j, gamma=1.0)
            A[i,j] = np.dot(vij, n)
    return A, RHS, Uinf, n

# def solve_gamma(A, RHS):
#     try:
#         return np.linalg.solve(A, RHS)
#     except np.linalg.LinAlgError:
#         return np.linalg.lstsq(A, RHS, rcond=1e-6)[0]

def solve_gamma(A, RHS):
    # Add small diagonal regularization to avoid singularities
    A_reg = A + np.eye(A.shape[0]) * 1e-6
    try:
        return np.linalg.solve(A_reg, RHS)
    except np.linalg.LinAlgError:
        # fallback to least squares with stronger damping
        U, s, Vt = np.linalg.svd(A_reg)
        # s_inv = np.array([1/x if x>1e-8 else 0 for x in s])
        s_inv = np.where(s > 1e-8, 1.0/s, 0.0)

        # return Vt.T @ np.diag(s_inv) @ U.T @ RHS
        return Vt.T @ (s_inv[:,None] * (U.T @ RHS))


def sectional_quantities(panels, gamma, Uinf, y_nodes, nx):
    ny = len(y_nodes)-1
    V = np.linalg.norm(Uinf); rho = 1.0
    sec = np.zeros((ny, 5))  # y_mid, gamma_sum, -, w, dL
    gamma_strip = np.zeros(ny)
    for j in range(ny):
        gsum = np.sum(gamma[j*nx:(j+1)*nx])
        ymid = 0.5*(y_nodes[j]+y_nodes[j+1])
        gamma_strip[j] = gsum; sec[j,0] = ymid
    # downwash
    for i in range(ny):
        Pc = np.array([0.25, sec[i,0], 0.0])
        wi = 0.0
        for j in range(ny):
            p0 = panels[j*nx]
            A_j = np.array([p0["xbL"], p0["yL"], 0.0])
            B_j = np.array([p0["xbR"], p0["yR"], 0.0])
            v = horseshoe_induced_velocity(Pc, A_j, B_j, gamma=gamma_strip[j])
            wi += v[2]
        sec[i,3] = wi
        dy = y_nodes[i+1]-y_nodes[i]
        sec[i,4] = rho*V*gamma_strip[i]*dy
    return sec

def treftz_induced_drag(sec, Uinf, Sref):
    V = np.linalg.norm(Uinf); rho = 1.0
    Di = np.sum(sec[:,4] * (sec[:,3]/V))
    q = 0.5*rho*V*V
    CDi = Di/(q*Sref)
    return CDi, Di

def run_vlm_on_stl(stl_path, aoa_list, nx=8, ny=40, sref_mode="FULL", xref=0.0, yref=0.0, zref=0.0):
    mesh = trimesh.load(stl_path, force='mesh')
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate([g for g in mesh.dump().geometry.values()])
    X, R = pca_align(mesh.vertices)
    ext = np.ptp(X, axis=0)   # [Δx, Δy, Δz]
    print("Raw extents (units of STL):", ext)
    # If span (ext[1]) looks like tens of THOUSANDS (mm), scale to meters:
    if ext[1] > 50.0:  # e.g., 7,000–10,000 for a 7–10 m span in mm
        X *= 0.3048     # mm → m
    print("Extent (x,y,z):", np.ptp(X, axis=0))

    yc, xle, xte, zqc = robust_le_te_from_slice(X, nbins=max(ny+5, 21))
    span = yc.max() - yc.min()
    # area_half = np.trapz((xte - xle), yc)
    area_half = np.trapezoid((xte - xle), yc)
    area_full = 2.0*area_half
    cref = area_full / (2.0*span)
    print("Span extent (y):", yc.min(), yc.max(), " -> span ≈", yc.max()-yc.min(), "m")
    ch = (xte - xle)
    print("Chord min/max:", ch.min(), ch.max(), "m")        
    if sref_mode.upper()=="FULL":
        Sref, Bref, Cref = area_full, 2.0*span, cref
    else:
        Sref, Bref, Cref = area_half, span, cref
    panels, y_nodes = build_vlm_lattice(yc, xle, xte, nx=nx, ny=ny)
    results = []
    for a in aoa_list:
        A, RHS, Uinf, n = assemble_influence(panels, a, Vmag=1.0)
        gamma = solve_gamma(A, RHS)
        sec = sectional_quantities(panels, gamma, Uinf, y_nodes, nx)
        L = np.sum(sec[:,4]) * (2.0 if sref_mode.upper()=="FULL" else 1.0)
        q = 0.5*1.0*1.0*1.0
        CL = L/(q*Sref)
        CDi, Di = treftz_induced_drag(sec, Uinf, Sref)
        # crude pitching moment about c/4 reference line (about y-axis)
        Mx=My=Mz=0.0
        for j in range(len(sec)):
            ymid = sec[j,0]
            xle_y = np.interp(ymid, yc, xle); xte_y = np.interp(ymid, yc, xte)
            x25 = xle_y + 0.25*(xte_y - xle_y)
            F = np.array([0.0, 0.0, sec[j,4]])
            r = np.array([x25 - xref, ymid - yref, - zref])
            M = np.cross(r, F)
            Mx += M[0]; My += M[1]; Mz += M[2]
        Cm = My/(q*Sref*Cref)
        results.append({"alpha": float(a), "CL": float(CL), "CDi": float(CDi), "Cm": float(Cm)})
    refs = {"Sref": float(Sref), "Bref": float(Bref), "Cref": float(Cref)}
    return results, refs

def main():
    ap = argparse.ArgumentParser(description="Approximate CL, CDi, Cm vs AoA from a wing STL using a VLM reconstructed from planform")
    ap.add_argument("stl", help="Wing STL (single piece recommended)")
    ap.add_argument("--aoa", nargs="+", type=float, default=[-4,0,4,8,12,16], help="AoA degrees list")
    ap.add_argument("--nx", type=int, default=8, help="Chordwise panels")
    ap.add_argument("--ny", type=int, default=40, help="Spanwise panels (per half)")
    ap.add_argument("--sref", choices=["FULL","HALF"], default="FULL", help="Reference area: FULL=both halves")
    ap.add_argument("--xref", type=float, default=0.0, help="Moment ref x")
    ap.add_argument("--yref", type=float, default=0.0, help="Moment ref y")
    ap.add_argument("--zref", type=float, default=0.0, help="Moment ref z")
    ap.add_argument("--save", action="store_true", help="Save JSON and PNG plots")
    args = ap.parse_args()

    results, refs = run_vlm_on_stl(args.stl, args.aoa, nx=args.nx, ny=args.ny,
                                   sref_mode=args.sref, xref=args.xref, yref=args.yref, zref=args.zref)
    print(json.dumps({"refs":refs, "polar":results}, indent=2))

    if args.save:
        try:
            import matplotlib.pyplot as plt
            A = [r["alpha"] for r in results]
            CL = [r["CL"] for r in results]
            CDi = [r["CDi"] for r in results]
            Cm = [r["Cm"] for r in results]
            plt.figure(); plt.plot(A, CL, 'o-'); plt.xlabel("AoA (deg)"); plt.ylabel("CL"); plt.grid(True); plt.savefig("CL_vs_AoA_vlm.png", dpi=160)
            plt.figure(); plt.plot(A, Cm, 'o-'); plt.xlabel("AoA (deg)"); plt.ylabel("Cm (c/4)"); plt.grid(True); plt.savefig("Cm_vs_AoA_vlm.png", dpi=160)
            plt.figure(); plt.plot(CL, CDi, 'o-'); plt.xlabel("CL"); plt.ylabel("CDi"); plt.grid(True); plt.savefig("CDi_vs_CL_vlm.png", dpi=160)
            print("[OK] Saved CL_vs_AoA_vlm.png, Cm_vs_AoA_vlm.png, CDi_vs_CL_vlm.png")
        except Exception as e:
            print("[WARN] Could not save plots (matplotlib missing):", e)

if __name__ == "__main__":
    main()