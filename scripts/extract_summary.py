#!/usr/bin/env python3
"""Extract compact plot-ready summaries from the raw kagome MC outputs.

Meant to run on the cluster next to the (large) raw ``*.out.h5`` files and emit
small text/npz summaries that the local plot scripts consume.  Two datasets,
two very different file layouts, selected with a subcommand:

  thermo  <dir>  -o run1_summary.csv
      run1-style anneal outputs (``/energy`` + ``/order`` groups).  For every
      parameter group (all filename params bar ``seed``) and every temperature
      it seed-averages the energy, specific heat, scalar chirality and
      sublattice/net magnetization order parameters.  The big ``/ssf`` dataset
      is never read.

  dw  <dir>  -o dw_energy.csv --profiles dw_profiles.npz
      dw_run1-style gradient-descent domain-wall outputs (``/domain_wall`` +
      ``/energy``).  Seed-averages the converged energy vs the scan temperature
      (``Tc``) per L, and the wall profiles chi(x), M(x) per (L, Tc) group.

Only numpy + h5py are required (no tqdm); corrupt / mid-write files are skipped
with a warning rather than aborting.
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import h5py


def parse_params(path):
    """key=value tokens from a filename stem into a dict (values kept as str)."""
    stem = re.sub(r'(\.[a-zA-Z][a-zA-Z0-9]*)+$', '', os.path.basename(path))
    params = {}
    for token in stem.split("_"):
        if "=" in token:
            k, v = token.split("=", 1)
            params[k] = v
    return params


def group_key(pm, drop=("seed",)):
    """Hashable key of all params except the dropped ones (e.g. seed)."""
    return tuple(sorted((k, v) for k, v in pm.items() if k not in drop))


# ---------------------------------------------------------------------------
# thermo (run1): /energy + /order, seed-averaged scalar observables vs T
# ---------------------------------------------------------------------------

def reduce_thermo_file(path):
    """Per-file scalar time series needed for the seed-averaged observables.

    Returns (T, dict of per-T arrays) or None if the file is unusable.

    All /energy and /order arrays are Sum_samples accumulators (the house
    "E, E2 += e, e*e" pattern, confirmed from energy_manager.hpp and from the
    mag2/mag identity in the data), so every quantity is divided by its group's
    n_samples to form the mean.  Energy is the per-unit-cell energy fed to
    sample() (total_energy_per_unit_cell), and there are n_spins/3 cells.

      * E_cell = <e>                              energy per unit cell
      * C      = N_cells (<e^2> - <e>^2) / T^2     specific heat per unit cell
      * chi    = <chi>, abschi = |<chi>|           scalar-chirality order param
      * m_sl   = mean_sl |<M_sl>|                  per-site sublattice moment
      * m_net  = |mean_sl <M_sl>|                  per-site net moment
    """
    with h5py.File(path, "r") as f:
        if "energy" not in f or "order" not in f:
            return None
        T = f["energy/T_list"][:]
        if not np.all(np.isfinite(T)):
            return None
        nE = f["energy/n_samples"][:].astype(float)
        E = f["energy/E"][:] / nE                 # <e> per cell
        E2 = f["energy/E2"][:] / nE               # <e^2>
        nO = f["order/n_samples"][:].astype(float)
        chi = f["order/scalar_chirality"][:] / nO
        mag = f["order/magnetization"][:] / nO[:, None, None]   # (nT, n_sl, 3)
        n_spins = int(f["ssf"].attrs["n_spins"]) if "ssf" in f and \
            "n_spins" in f["ssf"].attrs else mag.shape[1]

    n_sl = mag.shape[1]
    n_cells = n_spins / n_sl if n_spins else 1.0

    with np.errstate(divide="ignore", invalid="ignore"):
        C = n_cells * (E2 - E ** 2) / (T ** 2)

    msl = np.linalg.norm(mag, axis=2).mean(axis=1)       # mean_sl |<M_sl>|
    mnet = np.linalg.norm(mag.mean(axis=1), axis=1)      # |mean_sl <M_sl>|

    return T, {
        "E": E, "C": C,
        "chi": chi, "abschi": np.abs(chi),
        "msl": msl, "mnet": mnet,
    }


def _agg(stack):
    """Mean and standard error of the mean over the seed axis (axis 0)."""
    mean = np.nanmean(stack, axis=0)
    n = np.sum(np.isfinite(stack), axis=0)
    sd = np.nanstd(stack, axis=0, ddof=1) if stack.shape[0] > 1 else \
        np.zeros_like(mean)
    with np.errstate(invalid="ignore"):
        sem = sd / np.sqrt(np.maximum(n, 1))
    return mean, sem


def cmd_thermo(args):
    files = sorted(glob.glob(os.path.join(args.indir, "*.out.h5")))
    print(f"thermo: {len(files)} files in {args.indir}", file=sys.stderr)

    groups = {}       # key -> {'pm':.., 'T':.., obs: [per-file arrays]}
    skipped = 0
    for i, fp in enumerate(files):
        if i % 500 == 0:
            print(f"  {i}/{len(files)}", file=sys.stderr)
        try:
            red = reduce_thermo_file(fp)
        except Exception as e:
            print(f"  skip {os.path.basename(fp)}: {e}", file=sys.stderr)
            skipped += 1
            continue
        if red is None:
            skipped += 1
            continue
        T, obs = red
        pm = parse_params(fp)
        key = group_key(pm)
        g = groups.get(key)
        if g is None:
            g = groups[key] = {"pm": pm, "T": T,
                               "obs": {k: [] for k in obs}}
        if len(T) != len(g["T"]):
            skipped += 1
            continue
        for k, v in obs.items():
            g["obs"][k].append(v)

    print(f"thermo: {len(groups)} groups, {skipped} skipped", file=sys.stderr)

    obs_names = ["E", "C", "chi", "abschi", "msl", "mnet"]
    cols = ["L", "D", "Jc1", "d", "Tc", "sw", "n_seeds", "Ti", "T"]
    for o in obs_names:
        cols += [o, o + "_sem"]

    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for key, g in sorted(groups.items()):
            pm, T = g["pm"], g["T"]
            nseed = len(g["obs"]["E"])
            agg = {o: _agg(np.array(g["obs"][o])) for o in obs_names}
            for ti in range(len(T)):
                row = [pm.get("L"), pm.get("D"), pm.get("Jc1"), pm.get("d"),
                       pm.get("Tc"), pm.get("sw"), nseed, ti, f"{T[ti]:.6g}"]
                for o in obs_names:
                    m, s = agg[o]
                    row += [f"{m[ti]:.6g}", f"{s[ti]:.6g}"]
                w.writerow(row)
    print(f"wrote {args.output}", file=sys.stderr)


# ---------------------------------------------------------------------------
# dw (dw_run1): /domain_wall profiles + converged /energy, vs scan temp Tc
# ---------------------------------------------------------------------------

def reduce_dw_file(path):
    with h5py.File(path, "r") as f:
        if "domain_wall" not in f or "energy" not in f:
            return None
        dw = f["domain_wall"]
        x = dw["x"][:].astype(float)
        chi = dw["chi"][:].astype(float)
        M = dw["M"][:].astype(float)             # (nx, 3)
        E = f["energy/E"][:]
    E_final = float(E[np.isfinite(E)][-1]) if np.any(np.isfinite(E)) else np.nan
    return x, chi, M, E_final


def cmd_dw(args):
    files = sorted(glob.glob(os.path.join(args.indir, "*.out.h5")))
    print(f"dw: {len(files)} files in {args.indir}", file=sys.stderr)

    groups = {}    # key -> {'pm', 'x', 'chi':[], 'M':[], 'E':[]}
    skipped = 0
    for i, fp in enumerate(files):
        if i % 500 == 0:
            print(f"  {i}/{len(files)}", file=sys.stderr)
        try:
            red = reduce_dw_file(fp)
        except Exception as e:
            print(f"  skip {os.path.basename(fp)}: {e}", file=sys.stderr)
            skipped += 1
            continue
        if red is None:
            skipped += 1
            continue
        x, chi, M, E_final = red
        pm = parse_params(fp)
        key = group_key(pm)
        g = groups.get(key)
        if g is None:
            g = groups[key] = {"pm": pm, "x": x, "chi": [], "M": [], "E": []}
        if len(x) != len(g["x"]):
            skipped += 1
            continue
        g["chi"].append(chi)
        g["M"].append(M)
        g["E"].append(E_final)

    print(f"dw: {len(groups)} groups, {skipped} skipped", file=sys.stderr)

    # energy summary CSV (vs Tc, per L)
    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["L", "Lx", "D", "Jc1", "d", "Dsia", "Tc",
                    "n_seeds", "E_final", "E_final_sem"])
        for key, g in sorted(groups.items()):
            pm = g["pm"]
            Es = np.array(g["E"])
            n = int(np.sum(np.isfinite(Es)))
            m = np.nanmean(Es) if n else np.nan
            sem = (np.nanstd(Es, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
            w.writerow([pm.get("L"), pm.get("Lx"), pm.get("D"), pm.get("Jc1"),
                        pm.get("d"), pm.get("Dsia"), pm.get("Tc"),
                        n, f"{m:.6g}", f"{sem:.6g}"])
    print(f"wrote {args.output}", file=sys.stderr)

    # profiles npz (seed-averaged chi(x), M(x) per (L, Tc) group).  The wall
    # length nx grows with L, so rows are right-padded with NaN to the longest
    # profile; `nx` records each row's valid length and `x` is padded likewise.
    if args.profiles:
        rows = []
        for key, g in sorted(groups.items()):
            pm = g["pm"]
            cm, cs = _agg(np.array(g["chi"]))
            Mm = np.nanmean(np.array(g["M"]), axis=0)        # (nx, 3)
            rows.append(dict(L=float(pm.get("L", "nan")),
                             Tc=float(pm.get("Tc", "nan")),
                             n=len(g["chi"]), x=g["x"],
                             chi=cm, chi_sem=cs,
                             Mx=Mm[:, 0], My=Mm[:, 1], Mz=Mm[:, 2]))
        max_nx = max(len(r["x"]) for r in rows)

        def pad(a):
            out = np.full(max_nx, np.nan)
            out[:len(a)] = a
            return out

        np.savez(
            args.profiles,
            L=np.array([r["L"] for r in rows]),
            Tc=np.array([r["Tc"] for r in rows]),
            n_seeds=np.array([r["n"] for r in rows]),
            nx=np.array([len(r["x"]) for r in rows]),
            x=np.array([pad(r["x"]) for r in rows]),
            chi=np.array([pad(r["chi"]) for r in rows]),
            chi_sem=np.array([pad(r["chi_sem"]) for r in rows]),
            Mx=np.array([pad(r["Mx"]) for r in rows]),
            My=np.array([pad(r["My"]) for r in rows]),
            Mz=np.array([pad(r["Mz"]) for r in rows]))
        print(f"wrote {args.profiles}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("thermo")
    pt.add_argument("indir")
    pt.add_argument("-o", "--output", required=True)
    pt.set_defaults(func=cmd_thermo)

    pd = sub.add_parser("dw")
    pd.add_argument("indir")
    pd.add_argument("-o", "--output", required=True)
    pd.add_argument("--profiles", default=None)
    pd.set_defaults(func=cmd_dw)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
