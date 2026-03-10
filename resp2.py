#!/usr/bin/env python
"""
RESP2 Charge Pipeline CLI
==========================
Automated pipeline: SMILES/SDF → 3D conformer → xTB optimization → RESP/AM1-BCC charges → GAFF2 params

Usage:
    python resp2.py --smiles "CC(=O)O" --name acetic_acid --output charges/
    python resp2.py --sdf input.sdf --name ligand --output charges/
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdmolfiles, rdMolDescriptors

# ---------------------------------------------------------------------------
# Configuration – paths to external tools
# ---------------------------------------------------------------------------
XTB_BIN = os.environ.get("XTB_BIN", os.path.expanduser("~/miniforge3/envs/xtb/bin/xtb"))
ANTECHAMBER_BIN = os.environ.get(
    "ANTECHAMBER_BIN",
    os.path.expanduser("~/miniforge3/envs/AmberTools25/bin/antechamber"),
)
PARMCHK2_BIN = os.environ.get(
    "PARMCHK2_BIN",
    os.path.expanduser("~/miniforge3/envs/AmberTools25/bin/parmchk2"),
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1 – Load molecule from SMILES or SDF
# ---------------------------------------------------------------------------
def load_molecule(smiles: str | None = None, sdf: str | None = None) -> Chem.Mol:
    """Return an RDKit Mol with hydrogens from SMILES string or SDF file."""
    if smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        mol = Chem.AddHs(mol)
        return mol
    elif sdf:
        suppl = Chem.SDMolSupplier(sdf, removeHs=False)
        mol = next(iter(suppl), None)
        if mol is None:
            raise ValueError(f"Could not read molecule from SDF: {sdf}")
        mol = Chem.AddHs(mol)
        return mol
    else:
        raise ValueError("Provide --smiles or --sdf")


# ---------------------------------------------------------------------------
# Step 2 – Generate 3D conformer (ETKDG, 10 conformers, pick lowest MMFF)
# ---------------------------------------------------------------------------
def generate_3d(mol: Chem.Mol) -> Chem.Mol:
    """Embed 10 conformers with ETKDG and return mol with lowest-energy MMFF conformer."""
    params = AllChem.ETKDGv3()
    params.numThreads = 0
    params.randomSeed = 42

    cids = AllChem.EmbedMultipleConfs(mol, numConfs=10, params=params)
    if not cids:
        raise RuntimeError("ETKDG embedding failed – could not generate any conformers")

    # Optimise each with MMFF and score
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0)
    # results is list of (converged, energy) tuples
    energies = []
    for i, (converged, energy) in enumerate(results):
        if converged == -1:
            energies.append((i, float("inf")))
        else:
            energies.append((i, energy))

    best_idx = min(energies, key=lambda x: x[1])[0]
    log.info(f"Best conformer: {best_idx} (MMFF energy {energies[best_idx][1]:.2f} kcal/mol)")

    # Keep only the best conformer
    conf = mol.GetConformer(best_idx)
    new_mol = Chem.RWMol(mol)
    # Remove all conformers except the best
    confs_to_remove = [c.GetId() for c in new_mol.GetConformers() if c.GetId() != best_idx]
    for cid in confs_to_remove:
        new_mol.RemoveConformer(cid)

    return new_mol.GetMol()


# ---------------------------------------------------------------------------
# Helpers – XYZ I/O
# ---------------------------------------------------------------------------
def mol_to_xyz(mol: Chem.Mol, path: str) -> None:
    """Write RDKit mol to XYZ file."""
    conf = mol.GetConformer()
    natoms = mol.GetNumAtoms()
    lines = [str(natoms), ""]
    for i in range(natoms):
        pos = conf.GetAtomPosition(i)
        sym = mol.GetAtomWithIdx(i).GetSymbol()
        lines.append(f"{sym:>2s} {pos.x:14.8f} {pos.y:14.8f} {pos.z:14.8f}")
    Path(path).write_text("\n".join(lines) + "\n")


def xyz_to_mol(mol_template: Chem.Mol, xyz_path: str) -> Chem.Mol:
    """Update coordinates of mol_template from an XYZ file (atom order preserved)."""
    lines = Path(xyz_path).read_text().strip().split("\n")
    natoms = int(lines[0].strip())
    if natoms != mol_template.GetNumAtoms():
        raise ValueError("Atom count mismatch between template and XYZ")

    new_mol = Chem.RWMol(mol_template)
    conf = new_mol.GetConformer()
    for i in range(natoms):
        parts = lines[i + 2].split()
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        conf.SetAtomPosition(i, (x, y, z))
    return new_mol.GetMol()


# ---------------------------------------------------------------------------
# Step 3 – xTB pre-optimization
# ---------------------------------------------------------------------------
def xtb_optimize(mol: Chem.Mol, workdir: str, charge: int = 0) -> Chem.Mol:
    """Run GFN2-xTB geometry optimization and return updated mol."""
    input_xyz = os.path.join(workdir, "input.xyz")
    mol_to_xyz(mol, input_xyz)

    cmd = [
        XTB_BIN, "input.xyz",
        "--opt",
        "--gfn", "2",
        "--chrg", str(charge),
    ]
    log.info(f"Running xTB: {' '.join(cmd)}")
    result = subprocess.run(
        cmd, cwd=workdir, capture_output=True, text=True, timeout=600,
    )
    if result.returncode != 0:
        log.error(f"xTB stderr:\n{result.stderr[-2000:]}")
        raise RuntimeError(f"xTB optimization failed (return code {result.returncode})")

    opt_xyz = os.path.join(workdir, "xtbopt.xyz")
    if not os.path.isfile(opt_xyz):
        raise FileNotFoundError("xTB did not produce xtbopt.xyz")

    log.info("xTB optimization complete")
    return xyz_to_mol(mol, opt_xyz)


# ---------------------------------------------------------------------------
# Step 4 – Charge derivation: Psi4 RESP or AM1-BCC fallback
# ---------------------------------------------------------------------------
def try_psi4_resp(mol: Chem.Mol, workdir: str, charge: int = 0):
    """Attempt Psi4 HF/6-31G* ESP → RESP fit. Returns (charges, 'psi4-resp') or None."""
    try:
        import psi4  # noqa: F401
        import resp  # noqa: F401
    except ImportError:
        log.info("Psi4/resp not available – will use AM1-BCC fallback")
        return None

    try:
        xyz_path = os.path.join(workdir, "psi4_input.xyz")
        mol_to_xyz(mol, xyz_path)
        xyz_text = Path(xyz_path).read_text().strip().split("\n")
        coord_lines = "\n".join(xyz_text[2:])

        psi4.set_memory("2 GB")
        psi4.set_num_threads(2)
        psi4.core.set_output_file(os.path.join(workdir, "psi4_output.dat"), False)

        geom_str = f"{charge} 1\n{coord_lines}\nunits angstrom\n"
        psi4_mol = psi4.geometry(geom_str)
        psi4.set_options({"basis": "6-31G*"})
        e, wfn = psi4.energy("hf", return_wfn=True)

        options = {"VDW_SCALE_FACTORS": [1.4, 1.6, 1.8, 2.0],
                   "VDW_POINT_DENSITY": 1.0,
                   "RESP_A": 0.0005,
                   "RESP_B": 0.1}
        charges_dict = resp.resp([psi4_mol], [wfn], options)
        charges = list(charges_dict[1])
        log.info(f"Psi4 RESP charges obtained (sum={sum(charges):.4f})")
        return charges, "psi4-resp"
    except Exception as exc:
        log.warning(f"Psi4 RESP failed: {exc} – falling back to AM1-BCC")
        return None


def run_am1bcc(mol: Chem.Mol, workdir: str, charge: int = 0):
    """Derive AM1-BCC charges with antechamber. Returns (charges_list, 'am1-bcc')."""
    # Write mol2 via RDKit SDF → antechamber
    sdf_path = os.path.join(workdir, "input.sdf")
    writer = Chem.SDWriter(sdf_path)
    writer.write(mol)
    writer.close()

    out_mol2 = os.path.join(workdir, "bcc.mol2")
    cmd = [
        ANTECHAMBER_BIN,
        "-i", sdf_path,
        "-fi", "sdf",
        "-o", out_mol2,
        "-fo", "mol2",
        "-c", "bcc",          # AM1-BCC charges
        "-at", "gaff2",
        "-nc", str(charge),
        "-pf", "y",           # remove intermediate files
    ]
    log.info(f"Running antechamber AM1-BCC: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        log.error(f"antechamber stderr:\n{result.stderr[-2000:]}")
        raise RuntimeError(f"antechamber failed (return code {result.returncode})")

    if not os.path.isfile(out_mol2):
        raise FileNotFoundError("antechamber did not produce bcc.mol2")

    charges = parse_mol2_charges(out_mol2)
    log.info(f"AM1-BCC charges obtained (sum={sum(charges):.4f})")
    return charges, "am1-bcc", out_mol2


def parse_mol2_charges(mol2_path: str) -> list[float]:
    """Extract partial charges from a Tripos mol2 file."""
    charges = []
    in_atom_block = False
    for line in Path(mol2_path).read_text().split("\n"):
        if line.startswith("@<TRIPOS>ATOM"):
            in_atom_block = True
            continue
        if line.startswith("@<TRIPOS>") and in_atom_block:
            break
        if in_atom_block and line.strip():
            parts = line.split()
            if len(parts) >= 9:
                charges.append(float(parts[8]))
    return charges


# ---------------------------------------------------------------------------
# Step 5 – GAFF2 parameters: antechamber + parmchk2
# ---------------------------------------------------------------------------
def generate_gaff2(mol2_in: str, workdir: str, output_dir: str, name: str):
    """
    Produce final charges.mol2 (GAFF2 typed with charges) and charges.frcmod.
    If mol2_in already has GAFF2 types (from AM1-BCC path), we just copy.
    """
    final_mol2 = os.path.join(output_dir, "charges.mol2")
    final_frcmod = os.path.join(output_dir, "charges.frcmod")

    shutil.copy2(mol2_in, final_mol2)

    # parmchk2 for missing parameters
    cmd = [
        PARMCHK2_BIN,
        "-i", final_mol2,
        "-f", "mol2",
        "-o", final_frcmod,
        "-s", "gaff2",
    ]
    log.info(f"Running parmchk2: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        log.error(f"parmchk2 stderr:\n{result.stderr[-2000:]}")
        raise RuntimeError(f"parmchk2 failed (return code {result.returncode})")

    if not os.path.isfile(final_frcmod):
        raise FileNotFoundError("parmchk2 did not produce .frcmod")

    log.info(f"GAFF2 files written: {final_mol2}, {final_frcmod}")
    return final_mol2, final_frcmod


# ---------------------------------------------------------------------------
# Step 6 – Report
# ---------------------------------------------------------------------------
def write_report(output_dir: str, method: str, charges: list[float], mol: Chem.Mol):
    """Write charges_report.json."""
    charge_sum = sum(charges)

    # Approximate dipole from RDKit (Gasteiger for direction estimate)
    try:
        AllChem.ComputeGasteigerCharges(mol)
        dipole = float(rdMolDescriptors.CalcMolDescriptors(mol).get("ExactMolWt", 0))
    except Exception:
        dipole = None

    # Better: compute dipole from partial charges and coordinates
    conf = mol.GetConformer()
    dipole_vec = np.zeros(3)
    for i in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        q = charges[i] if i < len(charges) else 0.0
        dipole_vec += q * np.array([pos.x, pos.y, pos.z])
    # Convert e*Angstrom to Debye (1 e*A = 4.8032 D)
    dipole_magnitude = float(np.linalg.norm(dipole_vec) * 4.8032)

    report = {
        "method": method,
        "charge_sum": round(charge_sum, 6),
        "dipole_debye": round(dipole_magnitude, 4),
        "num_atoms": mol.GetNumAtoms(),
        "charges": [round(c, 6) for c in charges],
    }
    report_path = os.path.join(output_dir, "charges_report.json")
    Path(report_path).write_text(json.dumps(report, indent=2) + "\n")
    log.info(f"Report written: {report_path}")
    return report


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_pipeline(
    smiles: str | None = None,
    sdf: str | None = None,
    name: str = "molecule",
    output: str = "charges",
    charge: int = 0,
    skip_xtb: bool = False,
    force_am1bcc: bool = False,
):
    """Execute the full RESP2 charge pipeline."""
    output_dir = os.path.abspath(output)
    os.makedirs(output_dir, exist_ok=True)

    tmpdir = tempfile.mkdtemp(prefix=f"resp2_{name}_")
    log.info(f"Working directory: {tmpdir}")

    try:
        # Step 1 – Load
        log.info("=== Step 1: Loading molecule ===")
        mol = load_molecule(smiles=smiles, sdf=sdf)
        log.info(f"Loaded molecule: {mol.GetNumAtoms()} atoms (incl. H)")

        # Step 2 – 3D conformer
        log.info("=== Step 2: Generating 3D conformer (ETKDG) ===")
        mol = generate_3d(mol)

        # Step 3 – xTB optimization
        if not skip_xtb:
            log.info("=== Step 3: xTB pre-optimization ===")
            mol = xtb_optimize(mol, tmpdir, charge=charge)
        else:
            log.info("=== Step 3: Skipping xTB (--skip-xtb) ===")

        # Step 4 – Charges
        log.info("=== Step 4: Charge derivation ===")
        psi4_result = None
        if not force_am1bcc:
            psi4_result = try_psi4_resp(mol, tmpdir, charge=charge)

        if psi4_result is not None:
            charges, method = psi4_result
            # Still need to generate mol2 with antechamber for GAFF2 typing
            # Write SDF, run antechamber with resp charges overridden
            sdf_path = os.path.join(tmpdir, "input.sdf")
            writer = Chem.SDWriter(sdf_path)
            writer.write(mol)
            writer.close()
            mol2_path = os.path.join(tmpdir, "gaff2.mol2")
            cmd = [
                ANTECHAMBER_BIN,
                "-i", sdf_path, "-fi", "sdf",
                "-o", mol2_path, "-fo", "mol2",
                "-c", "rc", "-cf", "",  # we'll handle charges separately
                "-at", "gaff2",
                "-nc", str(charge),
                "-pf", "y",
            ]
            # For simplicity with Psi4 path, just use AM1-BCC mol2 and overwrite charges
            charges_am1, _, mol2_path = run_am1bcc(mol, tmpdir, charge=charge)
            _overwrite_mol2_charges(mol2_path, charges)
        else:
            charges, method, mol2_path = run_am1bcc(mol, tmpdir, charge=charge)

        # Step 5 – GAFF2 params
        log.info("=== Step 5: GAFF2 parametrization ===")
        final_mol2, final_frcmod = generate_gaff2(mol2_path, tmpdir, output_dir, name)

        # Step 6 – Report
        log.info("=== Step 6: Writing report ===")
        report = write_report(output_dir, method, charges, mol)

        log.info("=== Pipeline complete ===")
        log.info(f"  Method:     {method}")
        log.info(f"  Charge sum: {report['charge_sum']}")
        log.info(f"  Dipole:     {report['dipole_debye']} D")
        log.info(f"  Output:     {output_dir}/")
        return report

    finally:
        # Clean up temp dir
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass


def _overwrite_mol2_charges(mol2_path: str, charges: list[float]):
    """Replace charges in a mol2 file with the provided list."""
    lines = Path(mol2_path).read_text().split("\n")
    new_lines = []
    in_atom_block = False
    atom_idx = 0
    for line in lines:
        if line.startswith("@<TRIPOS>ATOM"):
            in_atom_block = True
            new_lines.append(line)
            continue
        if line.startswith("@<TRIPOS>") and in_atom_block:
            in_atom_block = False
        if in_atom_block and line.strip() and atom_idx < len(charges):
            parts = line.split()
            if len(parts) >= 9:
                parts[8] = f"{charges[atom_idx]:.6f}"
                atom_idx += 1
                # Reconstruct with fixed-width formatting
                new_lines.append(
                    f"{int(parts[0]):>7d} {parts[1]:<8s} "
                    f"{float(parts[2]):>10.4f} {float(parts[3]):>10.4f} {float(parts[4]):>10.4f} "
                    f"{parts[5]:<8s} {int(parts[6]):>3d} {parts[7]:<8s} {float(parts[8]):>10.6f}"
                )
                continue
        new_lines.append(line)
    Path(mol2_path).write_text("\n".join(new_lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="RESP2 Charge Pipeline: SMILES/SDF → xTB → RESP/AM1-BCC → GAFF2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--smiles", type=str, help="Input SMILES string")
    grp.add_argument("--sdf", type=str, help="Input SDF file path")

    parser.add_argument("--name", type=str, default="molecule", help="Molecule name (default: molecule)")
    parser.add_argument("--output", type=str, default="charges", help="Output directory (default: charges/)")
    parser.add_argument("--charge", type=int, default=0, help="Net molecular charge (default: 0)")
    parser.add_argument("--skip-xtb", action="store_true", help="Skip xTB pre-optimization")
    parser.add_argument("--force-am1bcc", action="store_true", help="Force AM1-BCC (skip Psi4 attempt)")

    args = parser.parse_args()
    run_pipeline(
        smiles=args.smiles,
        sdf=args.sdf,
        name=args.name,
        output=args.output,
        charge=args.charge,
        skip_xtb=args.skip_xtb,
        force_am1bcc=args.force_am1bcc,
    )


if __name__ == "__main__":
    main()
