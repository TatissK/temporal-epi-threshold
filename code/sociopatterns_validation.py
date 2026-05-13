"""
sociopatterns_validation.py
===========================
Validation empirique du framework structural-spectral sur données SocioPatterns réelles.

Usage
-----
1. Télécharger les datasets depuis http://www.sociopatterns.org/datasets/
   - HOSPITAL  : tij_hospital.dat        (format: t i j Si Sj)
   - PRIMARY   : primaryschool.csv        (format: t i j Ci Cj)
   - HIGHSCHOOL: High-School_data_2013.csv (format: t i j Ci)
   - HYPERTEXT : ht09_contact_list.dat    (format: t i j)
2. Placer les fichiers dans ./sociopatterns_data/
3. Lancer : python sociopatterns_validation.py

Les coefficients calibrés (cA, cH) sont copiés depuis simulation_v3.py
(calibrés sur données synthétiques) et appliqués SANS recalibration,
ce qui constitue la validation hors-distribution.

Licence données SocioPatterns : CC BY-NC-SA
Cite requis :
  - HOSPITAL  : Vanhems et al., PLoS ONE 8(9), e73970 (2013)
  - PRIMARY   : Gemmetto et al., BMC Infect. Dis. 14:695 (2014)
  - HIGHSCHOOL: Fournet & Barrat, PLoS ONE 9(9), e107878 (2014)
  - HYPERTEXT : Isella et al., J. Theor. Biol. 271(1):166-180 (2011)
"""

import numpy as np
import scipy.linalg as la
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, csv, warnings
from collections import defaultdict
warnings.filterwarnings('ignore')

# ── Répertoires ───────────────────────────────────────────────────────────────
DATA_DIR  = './sociopatterns_data'   # fichiers .dat / .csv téléchargés ici
OUT_DIR   = './sociopatterns_output'
os.makedirs(OUT_DIR, exist_ok=True)

# ── Paramètres ────────────────────────────────────────────────────────────────
WINDOW_SEC  = 300      # fenêtre de snapshot : 5 minutes (300 s)
MU          = 0.5      # taux de guérison (identique à simulation_v3)
N_BETA      = 30       # grille β pour susceptibility peak
N_MC        = 30       # répétitions Monte Carlo par β
RNG         = np.random.default_rng(seed=2025)

# ── Coefficients calibrés (simulation_v3.py, graine 2025, split stratifié) ──
# Copiés EXACTEMENT depuis la sortie de simulation_v3 — NE PAS RECALIBRER
# Form.(A): log λ̂c = a0 + a1*(1/λ̄) + a2*log(Ē/λ̄) + a3*σ²
COEF_A = None   # sera chargé depuis results_v3_all.csv si disponible

# Form.(H): log λ̂c = c0 + c1*(1/λ̄) + c2*σ²
# Form.(A): log λ̂c = a0 + a1*(1/λ̄) + a2*log(Ē/λ̄) + a3*σ²
# Coefficients EXACTS recalculés depuis results_v3_all.csv
# (ridge λ_r=0.05, split stratifié 25/15, graine 2025)
# MARE test vérifié : A=32.76%  H=33.72%
COEF_A_DEFAULT = np.array([-2.462411, 0.197738, 0.131813, 0.058295])
COEF_H_DEFAULT = np.array([-2.032138, 0.200083, 0.046561])

plt.rcParams.update({'font.family': 'serif', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'savefig.dpi': 200,
                     'savefig.bbox': 'tight', 'axes.grid': True,
                     'grid.alpha': 0.3, 'grid.linestyle': '--'})

# ── Fonctions spectrales (identiques à simulation_v3) ─────────────────────────
def sp(A):
    """Rayon spectral de A."""
    if A.sum() == 0:
        return 1e-6
    return max(float(np.max(np.abs(la.eigvalsh(A)))), 1e-6)

def eg(A):
    """Énergie spectrale de A."""
    if A.sum() == 0:
        return 1e-6
    return float(np.sum(np.abs(la.eigvalsh(A))))

def descriptors(snaps):
    """
    Calcule (λ̄, Ē, σ², lams) à partir d'une liste de matrices d'adjacence.
    Retourne :
        lb   : rayon spectral de la matrice agrégée
        eb   : énergie temporelle moyenne
        s2   : variabilité spectrale temporelle
        lams : array des λ_1^(t)
    """
    Ab  = np.mean(snaps, axis=0)
    lb  = sp(Ab)
    lams = np.array([sp(A) for A in snaps])
    eb  = float(np.mean([eg(A) for A in snaps]))
    s2  = float(np.var(lams))
    return lb, eb, s2, lams

# ── Simulation SIS (identique à simulation_v3) ────────────────────────────────
def sis_one(snaps, beta, mu, rng):
    n  = snaps[0].shape[0]
    s  = np.zeros(n)
    s[rng.integers(n)] = 1.0
    for A in snaps:
        ns = s.copy()
        ii = np.where(s == 1)[0]
        si = np.where(s == 0)[0]
        if len(ii) == 0:
            break
        for i in si:
            if rng.random() < 1 - np.exp(-beta * (A[i] @ s)):
                ns[i] = 1.0
        for i in ii:
            if rng.random() < mu:
                ns[i] = 0.0
        s = ns
    return s.mean()

def estimate_threshold(snaps, mu, nb=N_BETA, nm=N_MC, rng=None):
    """
    Estimation de λ_c^sim par la méthode du pic de susceptibilité.
    Identique à Algorithm 1 de simulation_v3.
    """
    lb = descriptors(snaps)[0]
    blo = max(0.005, mu / max(lb * 5, 0.1))
    bhi = min(0.99,  mu / max(lb * 0.05, 0.01))
    bhi = max(bhi, blo * 6)
    betas = np.linspace(blo, bhi, nb)
    ch = []
    for b in betas:
        rs = np.array([sis_one(snaps, b, mu, rng) for _ in range(nm)])
        ch.append(snaps[0].shape[0] * rs.var() / (rs.mean() + 1e-9))
    return float(betas[int(np.argmax(ch))])

# ── Prédictions des formules ──────────────────────────────────────────────────
def predict(lb, eb, s2, coef_A=None, coef_H=None):
    """
    Applique Form.(A) et Form.(H) SANS recalibration.
    Retourne (pred_A, pred_H, pred_QMF).
    """
    if coef_A is None:
        coef_A = COEF_A_DEFAULT
    if coef_H is None:
        coef_H = COEF_H_DEFAULT

    lr = np.log(eb / lb + 1e-9)

    xA = np.array([1.0, 1.0/lb, lr, s2])
    xH = np.array([1.0, 1.0/lb, s2])

    pred_A   = float(np.exp(np.dot(xA, coef_A)))
    pred_H   = float(np.exp(np.dot(xH, coef_H)))
    pred_QMF = float(MU / lb)

    return pred_A, pred_H, pred_QMF

# ── Parseurs SocioPatterns ────────────────────────────────────────────────────
def _build_snapshots(contacts, n_nodes, id_map, window_sec):
    """
    Construit la liste de matrices d'adjacence par fenêtres temporelles.
    contacts : liste de (t, i, j) avec t en secondes
    Retourne (snaps, T) avec snaps = liste de np.ndarray (n×n).
    """
    if not contacts:
        return [], 0
    t_min = min(c[0] for c in contacts)
    t_max = max(c[0] for c in contacts)
    T = max(1, int((t_max - t_min) // window_sec) + 1)
    n = n_nodes
    snap_dict = defaultdict(lambda: np.zeros((n, n)))
    for t, i, j in contacts:
        k = int((t - t_min) // window_sec)
        snap_dict[k][id_map[i], id_map[j]] = 1.0
        snap_dict[k][id_map[j], id_map[i]] = 1.0
    snaps = [snap_dict[k] for k in range(T)]
    # Supprimer les snapshots entièrement nuls (pas de contacts sur la fenêtre)
    snaps = [s for s in snaps if s.sum() > 0]
    return snaps, len(snaps)

def parse_hospital(filepath):
    """
    Format : t i j Si Sj  (t en secondes, contacts de 20s)
    Retourne (snaps, metadata)
    """
    contacts = []
    ids = set()
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                t, i, j = int(parts[0]), int(parts[1]), int(parts[2])
                contacts.append((t, i, j))
                ids.update([i, j])
            except ValueError:
                continue
    id_map = {v: k for k, v in enumerate(sorted(ids))}
    n = len(ids)
    snaps, T = _build_snapshots(contacts, n, id_map, WINDOW_SEC)
    return snaps, {'name': 'HOSPITAL', 'n': n, 'T': T, 'n_contacts': len(contacts),
                   'cite': 'Vanhems et al., PLoS ONE 8(9):e73970 (2013)'}

def parse_primary_school(filepath):
    """
    Format : t i j Ci Cj  (t en secondes)
    """
    contacts = []
    ids = set()
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                t, i, j = int(parts[0]), int(parts[1]), int(parts[2])
                contacts.append((t, i, j))
                ids.update([i, j])
            except ValueError:
                continue
    id_map = {v: k for k, v in enumerate(sorted(ids))}
    n = len(ids)
    snaps, T = _build_snapshots(contacts, n, id_map, WINDOW_SEC)
    return snaps, {'name': 'PRIMARY SCHOOL', 'n': n, 'T': T, 'n_contacts': len(contacts),
                   'cite': 'Gemmetto et al., BMC Infect. Dis. 14:695 (2014)'}

def parse_highschool(filepath):
    """
    Format : t i j Ci  (ou t i j Ci Cj)
    """
    contacts = []
    ids = set()
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                t, i, j = int(parts[0]), int(parts[1]), int(parts[2])
                contacts.append((t, i, j))
                ids.update([i, j])
            except ValueError:
                continue
    id_map = {v: k for k, v in enumerate(sorted(ids))}
    n = len(ids)
    snaps, T = _build_snapshots(contacts, n, id_map, WINDOW_SEC)
    return snaps, {'name': 'HIGH SCHOOL', 'n': n, 'T': T, 'n_contacts': len(contacts),
                   'cite': 'Fournet & Barrat, PLoS ONE 9(9):e107878 (2014)'}

def parse_hypertext(filepath):
    """
    Format : t i j  (t en secondes)
    """
    contacts = []
    ids = set()
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                t, i, j = int(parts[0]), int(parts[1]), int(parts[2])
                contacts.append((t, i, j))
                ids.update([i, j])
            except ValueError:
                continue
    id_map = {v: k for k, v in enumerate(sorted(ids))}
    n = len(ids)
    snaps, T = _build_snapshots(contacts, n, id_map, WINDOW_SEC)
    return snaps, {'name': 'HYPERTEXT 2009', 'n': n, 'T': T, 'n_contacts': len(contacts),
                   'cite': 'Isella et al., J. Theor. Biol. 271(1):166 (2011)'}

# ── Catalogue des fichiers attendus ──────────────────────────────────────────
DATASETS = [
    {
        'key'    : 'HOSPITAL',
        'files'  : ['tij_hospital.dat', 'tij_HOSPITAL.dat', 'hospital.dat'],
        'parser' : parse_hospital,
    },
    {
        'key'    : 'PRIMARY',
        'files'  : ['primaryschool.csv', 'primary_school.dat', 'primaryschool.dat'],
        'parser' : parse_primary_school,
    },
    {
        'key'    : 'HIGHSCHOOL',
        'files'  : ['High-School_data_2013.csv', 'highschool_2013.csv',
                    'highschool.dat', 'HS2013.csv'],
        'parser' : parse_highschool,
    },
    {
        'key'    : 'HYPERTEXT',
        'files'  : ['ht09_contact_list.dat', 'hypertext09.dat', 'ht09.dat'],
        'parser' : parse_hypertext,
    },
]

def find_file(candidates):
    for fname in candidates:
        path = os.path.join(DATA_DIR, fname)
        if os.path.isfile(path):
            return path
    return None

# ── Pipeline principal ────────────────────────────────────────────────────────
def run_validation():
    print("=" * 70)
    print("  Validation empirique SocioPatterns")
    print(f"  Fenêtre snapshot : {WINDOW_SEC}s | μ = {MU}")
    print("  Coefficients : synthétiques (sans recalibration)")
    print("=" * 70)

    results = []

    for ds in DATASETS:
        path = find_file(ds['files'])
        if path is None:
            print(f"\n  [{ds['key']}] ⚠  Fichier non trouvé dans {DATA_DIR}/")
            print(f"           Cherché : {ds['files']}")
            print(f"           Télécharger depuis http://www.sociopatterns.org/datasets/")
            continue

        print(f"\n  [{ds['key']}] Chargement de {os.path.basename(path)} ...")
        snaps, meta = ds['parser'](path)
        if len(snaps) < 5:
            print(f"  [{ds['key']}] ⚠  Trop peu de snapshots ({len(snaps)}) — ignorer")
            continue

        print(f"  [{ds['key']}] n={meta['n']}, T={meta['T']} snapshots, "
              f"{meta['n_contacts']} contacts")

        # Descripteurs
        lb, eb, s2, lams = descriptors(snaps)
        lr = np.log(eb / lb + 1e-9)
        print(f"  [{ds['key']}] λ̄={lb:.4f}  Ē={eb:.2f}  σ²={s2:.4f}  "
              f"log(Ē/λ̄)={lr:.4f}")

        # Seuil simulé
        print(f"  [{ds['key']}] Estimation λ_c^sim (peut prendre 1-3 min)...")
        lc_sim = estimate_threshold(snaps, MU, rng=RNG)
        print(f"  [{ds['key']}] λ_c^sim = {lc_sim:.4f}")

        # Prédictions (SANS recalibration)
        pred_A, pred_H, pred_QMF = predict(lb, eb, s2)

        mare_A   = abs(pred_A   - lc_sim) / (lc_sim + 1e-9) * 100
        mare_H   = abs(pred_H   - lc_sim) / (lc_sim + 1e-9) * 100
        mare_QMF = abs(pred_QMF - lc_sim) / (lc_sim + 1e-9) * 100

        print(f"  [{ds['key']}] Prédictions :")
        print(f"    Form.(A) = {pred_A:.4f}  MARE = {mare_A:.1f}%")
        print(f"    Form.(H) = {pred_H:.4f}  MARE = {mare_H:.1f}%")
        print(f"    QMF      = {pred_QMF:.4f}  MARE = {mare_QMF:.1f}%")

        results.append({
            'dataset' : ds['key'],
            'n'       : meta['n'],
            'T'       : meta['T'],
            'lb'      : lb,
            'eb'      : eb,
            's2'      : s2,
            'lr'      : lr,
            'lc_sim'  : lc_sim,
            'pred_A'  : pred_A,
            'pred_H'  : pred_H,
            'pred_QMF': pred_QMF,
            'mare_A'  : mare_A,
            'mare_H'  : mare_H,
            'mare_QMF': mare_QMF,
            'cite'    : meta['cite'],
        })

    if not results:
        print("\n  Aucun dataset trouvé. Placez les fichiers dans :", DATA_DIR)
        print("  Le script crée un exemple synthétique pour tester la pipeline.")
        _run_synthetic_demo()
        return

    # ── Résumé ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  RÉSUMÉ DE VALIDATION EMPIRIQUE")
    print("=" * 70)
    header = f"{'Dataset':<16} {'n':>5} {'T':>5} {'λ̄':>7} {'σ²':>7} "
    header += f"{'λ_c^sim':>9} {'PA':>8} {'PH':>8} {'PQMF':>8} "
    header += f"{'MARE_A':>8} {'MARE_H':>8} {'MARE_QMF':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"  {r['dataset']:<14} {r['n']:>5} {r['T']:>5} "
              f"{r['lb']:>7.4f} {r['s2']:>7.4f} {r['lc_sim']:>9.4f} "
              f"{r['pred_A']:>8.4f} {r['pred_H']:>8.4f} {r['pred_QMF']:>8.4f} "
              f"{r['mare_A']:>7.1f}% {r['mare_H']:>7.1f}% {r['mare_QMF']:>9.1f}%")

    # MARE global empirique
    if len(results) > 1:
        gA   = np.mean([r['mare_A']   for r in results])
        gH   = np.mean([r['mare_H']   for r in results])
        gQMF = np.mean([r['mare_QMF'] for r in results])
        print(f"\n  MARE global empirique  Form.(A)={gA:.1f}%  "
              f"Form.(H)={gH:.1f}%  QMF={gQMF:.1f}%")

    # ── Sauvegarde CSV ────────────────────────────────────────────────────────
    csv_path = os.path.join(OUT_DIR, 'empirical_validation.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\n  CSV sauvegardé : {csv_path}")

    # ── Figure scatter empirique ──────────────────────────────────────────────
    _plot_scatter(results)

    # ── Génération du snippet LaTeX Table ────────────────────────────────────
    _latex_table(results)

    return results


def _plot_scatter(results):
    """Figure scatter préd vs sim pour les données réelles."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    fig.suptitle('Empirical validation on SocioPatterns datasets\n'
                 '(coefficients calibrated on synthetic data only — no re-calibration)',
                 fontsize=10)
    colors = {'HOSPITAL': '#e41a1c', 'PRIMARY': '#377eb8',
              'HIGHSCHOOL': '#4daf4a', 'HYPERTEXT': '#984ea3'}
    markers = {'HOSPITAL': 'o', 'PRIMARY': 's', 'HIGHSCHOOL': '^', 'HYPERTEXT': 'D'}

    lcs  = np.array([r['lc_sim'] for r in results])
    pA   = np.array([r['pred_A'] for r in results])
    pH   = np.array([r['pred_H'] for r in results])
    pQMF = np.array([r['pred_QMF'] for r in results])

    for ax, (key, preds, title) in zip(axes, [
        ('A',   pA,  'Form.(A) — log-linear'),
        ('H',   pH,  'Form.(H) — hybrid minimal'),
    ]):
        lmin = min(lcs.min(), preds.min()) * 0.85
        lmax = max(lcs.max(), preds.max()) * 1.15
        ax.plot([lmin, lmax], [lmin, lmax], 'k--', lw=1, alpha=0.5, label='Perfect')

        for r, lc_s, p in zip(results, lcs, preds):
            c = colors.get(r['dataset'], 'gray')
            m = markers.get(r['dataset'], 'o')
            ax.scatter(lc_s, p, c=c, marker=m, s=120, zorder=5, label=r['dataset'])
            ax.annotate(r['dataset'], (lc_s, p), textcoords='offset points',
                        xytext=(6, 4), fontsize=8)

        mare_v = np.mean([abs(p - lc) / (lc + 1e-9) * 100
                          for p, lc in zip(preds, lcs)])
        ax.text(0.05, 0.93, f'MARE = {mare_v:.1f}%', transform=ax.transAxes,
                fontsize=9, va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))
        ax.set_xlabel(r'$\lambda_c^{\rm sim}$', fontsize=11)
        if ax is axes[0]:
            ax.set_ylabel(r'$\hat{\lambda}_c$', fontsize=11)
        ax.set_title(title, fontsize=10)

    # Légende unique
    handles = [plt.scatter([], [], c=colors.get(k, 'gray'), marker=markers.get(k, 'o'),
                           s=80, label=k)
               for k in ['HOSPITAL', 'PRIMARY', 'HIGHSCHOOL', 'HYPERTEXT']]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, -0.07))
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, 'fig7_empirical_scatter.pdf')
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"  Figure 7 sauvegardée : {fig_path}")


def _latex_table(results):
    """Génère le code LaTeX pour le Tableau de validation empirique (Section 5)."""
    lines = []
    lines.append(r"\begin{table}[htb]")
    lines.append(r"\centering")
    lines.append(r"\caption{Empirical validation on SocioPatterns temporal contact networks.")
    lines.append(r"Prediction formulas calibrated exclusively on synthetic data (Section~\ref{sec:formulas})")
    lines.append(r"and applied without re-calibration. MARE values in \%.}")
    lines.append(r"\label{tab:empirical}")
    lines.append(r"\begin{tabular}{lrrrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Dataset & $n$ & $T$ & $\bar\lambda_1$ & $\sigma^2$ & "
                 r"$\lambda_c^{\rm sim}$ & $\hat\lambda_c^{(A)}$ & "
                 r"$\hat\lambda_c^{(H)}$ & MARE$_A$ & MARE$_H$ \\")
    lines.append(r"\midrule")
    for r in results:
        lines.append(
            f"  {r['dataset']} & {r['n']} & {r['T']} & "
            f"{r['lb']:.3f} & {r['s2']:.3f} & {r['lc_sim']:.3f} & "
            f"{r['pred_A']:.3f} & {r['pred_H']:.3f} & "
            f"{r['mare_A']:.1f}\\% & {r['mare_H']:.1f}\\% \\\\"
        )
    if len(results) > 1:
        gA = np.mean([r['mare_A'] for r in results])
        gH = np.mean([r['mare_H'] for r in results])
        lines.append(r"\midrule")
        lines.append(f"  \\textbf{{Mean}} & & & & & & & & "
                     f"\\textbf{{{gA:.1f}\\%}} & \\textbf{{{gH:.1f}\\%}} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex_path = os.path.join(OUT_DIR, 'table_empirical.tex')
    with open(tex_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"  Snippet LaTeX sauvegardé : {tex_path}")
    print("\n  --- Aperçu LaTeX ---")
    print('\n'.join(lines))


def _run_synthetic_demo():
    """
    Démo sur un réseau synthétique de type HOSPITAL (n≈75, T≈100)
    pour tester la pipeline sans données SocioPatterns.
    """
    print("\n  === DÉMO SYNTHÉTIQUE (proxy HOSPITAL) ===")
    import networkx as nx

    def gen_hospital_like(n, T, rng):
        snaps = []
        for _ in range(T):
            G = nx.erdos_renyi_graph(n, 0.08, seed=int(rng.integers(1e7)))
            snaps.append(nx.to_numpy_array(G))
        return snaps

    snaps = gen_hospital_like(75, 100, RNG)
    lb, eb, s2, _ = descriptors(snaps)
    lc_sim = estimate_threshold(snaps, MU, rng=RNG)
    pred_A, pred_H, pred_QMF = predict(lb, eb, s2)
    print(f"  λ̄={lb:.4f}  Ē={eb:.2f}  σ²={s2:.4f}")
    print(f"  λ_c^sim={lc_sim:.4f}")
    print(f"  Form.(A)={pred_A:.4f}  MARE={abs(pred_A-lc_sim)/(lc_sim+1e-9)*100:.1f}%")
    print(f"  Form.(H)={pred_H:.4f}  MARE={abs(pred_H-lc_sim)/(lc_sim+1e-9)*100:.1f}%")
    print(f"  QMF     ={pred_QMF:.4f}  MARE={abs(pred_QMF-lc_sim)/(lc_sim+1e-9)*100:.1f}%")
    print("\n  Pipeline OK. Placez les vrais fichiers SocioPatterns dans :", DATA_DIR)


# ── Point d'entrée ────────────────────────────────────────────────────────────
if __name__ == '__main__':
    run_validation()
