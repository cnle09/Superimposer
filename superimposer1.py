import sys
import os
import numpy as np
from typing import List, Tuple, Optional, Dict
import argparse

def read_pdb_atoms(pdb_file: str, chain_id: str = None) -> List[Dict]:
    """Read ATOM records from a PDB file, optionally filtering by chain"""
    atoms = []
    try:
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith('ATOM'):
                    if len(line) >= 54:
                        atom_chain = line[21]
                        if chain_id is not None and atom_chain != chain_id:
                            continue
                        residue_name = line[17:20].strip()
                        if residue_name in ['HOH', 'WAT', 'H2O']:
                            continue
                        atom = {
                            'line': line.rstrip(),
                            'atom_name': line[12:16].strip(),
                            'residue_name': residue_name,
                            'chain': atom_chain,
                            'residue_num': int(line[22:26].strip()),
                            'x': float(line[30:38].strip()),
                            'y': float(line[38:46].strip()),
                            'z': float(line[46:54].strip())
                        }
                        atoms.append(atom)
    except FileNotFoundError:
        print(f"Error: File '{pdb_file}' not found.")
        return []
    except Exception as e:
        print(f"Error reading {pdb_file}: {e}")
        return []
    return atoms

def read_all_pdb_lines(pdb_file: str) -> List[str]:
    """Read all lines from a PDB file"""
    try:
        with open(pdb_file, 'r') as f:
            return [line.rstrip() for line in f]
    except FileNotFoundError:
        print(f"Error: File '{pdb_file}' not found.")
        return []

def get_ca_atoms(atoms: List[Dict]) -> List[Dict]:
    """Filter to get only C-alpha atoms"""
    return [atom for atom in atoms if atom['atom_name'] == 'CA']

def get_backbone_atoms(atoms: List[Dict]) -> List[Dict]:
    """Filter to get backbone atoms (N, CA, C, O)"""
    backbone_names = {'N', 'CA', 'C', 'O'}
    return [atom for atom in atoms if atom['atom_name'] in backbone_names]

def align_sequences_simple(atoms1: List[Dict], atoms2: List[Dict]) -> Tuple[List[int], List[int]]:
    """Simple sequence alignment based on residue numbers"""
    residues1 = {}
    residues2 = {}
    
    for atom in atoms1:
        res_key = atom['residue_num']
        if res_key not in residues1:
            residues1[res_key] = atom['residue_name']
    
    for atom in atoms2:
        res_key = atom['residue_num']
        if res_key not in residues2:
            residues2[res_key] = atom['residue_name']
    
    common_residues = set(residues1.keys()) & set(residues2.keys())
    common_residues = sorted(common_residues)
    
    indices1 = []
    indices2 = []
    
    for res_num in common_residues:
        res_atoms1 = [i for i, atom in enumerate(atoms1) if atom['residue_num'] == res_num]
        res_atoms2 = [i for i, atom in enumerate(atoms2) if atom['residue_num'] == res_num]
        indices1.extend(res_atoms1)
        indices2.extend(res_atoms2)
    
    return indices1, indices2

def kabsch_algorithm(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Kabsch algorithm for optimal superposition"""
    centroid_P = np.mean(P, axis=0)
    centroid_Q = np.mean(Q, axis=0)
    
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q
    
    H = Q_centered.T @ P_centered
    U, S, Vt = np.linalg.svd(H)
    
    R = Vt.T @ U.T
    
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    t = centroid_P - R @ centroid_Q
    
    Q_aligned = (R @ Q.T).T + t
    diff = P - Q_aligned
    rmsd = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
    
    return R, t, rmsd

def transform_coordinates(atoms: List[Dict], R: np.ndarray, t: np.ndarray) -> List[Dict]:
    """Apply rotation and translation to atom coordinates"""
    transformed_atoms = []
    for atom in atoms:
        coords = np.array([atom['x'], atom['y'], atom['z']])
        new_coords = R @ coords + t
        new_atom = atom.copy()
        new_atom['x'] = new_coords[0]
        new_atom['y'] = new_coords[1]
        new_atom['z'] = new_coords[2]
        transformed_atoms.append(new_atom)
    return transformed_atoms

def update_pdb_line_coordinates(line: str, x: float, y: float, z: float) -> str:
    """Update coordinates in a PDB line"""
    if not line.startswith(('ATOM', 'HETATM')):
        return line
    return (line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:])

def list_chains(pdb_file: str) -> List[str]:
    """List all chains in a PDB file"""
    chains = set()
    try:
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith('ATOM'):
                    if len(line) > 21:
                        chains.add(line[21])
    except FileNotFoundError:
        print(f"Error: File '{pdb_file}' not found.")
        return []
    return sorted(list(chains))

def write_transformed_structure(input_file: str, output_file: str, chain_id: str, 
                              coord_map: Dict, transform_only_chain: bool = False):
    """Write transformed structure to file"""
    with open(output_file, 'w') as f:
        with open(input_file, 'r') as input_f:
            for line in input_f:
                if line.startswith('ATOM'):
                    chain = line[21]
                    if transform_only_chain and chain != chain_id:
                        f.write(line)
                        continue
                    try:
                        residue_num = int(line[22:26].strip())
                        atom_name = line[12:16].strip()
                        key = (chain, residue_num, atom_name)
                        if key in coord_map:
                            x, y, z = coord_map[key]
                            new_line = update_pdb_line_coordinates(line, x, y, z)
                            f.write(new_line + '\n')
                        else:
                            f.write(line)
                    except:
                        f.write(line)
                else:
                    f.write(line)
        f.write("END\n")

def superimpose_pdb_files(ref_pdb: str, mobile_pdb: str, ref_chain: str, mobile_chain: str,
                         ref_output: str, mobile_output: str, alignment_atoms: str = 'ca'):
    """Superimpose two PDB files and write separate output files"""
    print(f"Reading reference structure: {ref_pdb}, chain {ref_chain}")
    ref_atoms = read_pdb_atoms(ref_pdb, ref_chain)
    
    print(f"Reading mobile structure: {mobile_pdb}, chain {mobile_chain}")
    mobile_atoms = read_pdb_atoms(mobile_pdb, mobile_chain)
    
    if not ref_atoms or not mobile_atoms:
        print("Error: Could not read atoms from one or both files")
        return False
    
    # Filter atoms for alignment
    if alignment_atoms == 'ca':
        ref_align_atoms = get_ca_atoms(ref_atoms)
        mobile_align_atoms = get_ca_atoms(mobile_atoms)
        print("Using C-alpha atoms for alignment")
    elif alignment_atoms == 'backbone':
        ref_align_atoms = get_backbone_atoms(ref_atoms)
        mobile_align_atoms = get_backbone_atoms(mobile_atoms)
        print("Using backbone atoms for alignment")
    else:
        ref_align_atoms = ref_atoms
        mobile_align_atoms = mobile_atoms
        print("Using all atoms for alignment")
    
    # Align sequences
    ref_indices, mobile_indices = align_sequences_simple(ref_align_atoms, mobile_align_atoms)
    
    if not ref_indices or not mobile_indices:
        print("Error: No common residues found for alignment")
        return False
    
    # Extract coordinates for alignment
    ref_coords = np.array([[ref_align_atoms[i]['x'], ref_align_atoms[i]['y'], ref_align_atoms[i]['z']] 
                          for i in ref_indices])
    mobile_coords = np.array([[mobile_align_atoms[i]['x'], mobile_align_atoms[i]['y'], mobile_align_atoms[i]['z']] 
                             for i in mobile_indices])
    
    # Perform Kabsch alignment
    R, t, rmsd = kabsch_algorithm(ref_coords, mobile_coords)
    print(f"RMSD after alignment: {rmsd:.3f} Å")
    
    # Transform all mobile atoms
    all_mobile_atoms = read_pdb_atoms(mobile_pdb)
    transformed_atoms = transform_coordinates(all_mobile_atoms, R, t)
    
    # Create coordinate mapping
    coord_map = {}
    for orig, trans in zip(all_mobile_atoms, transformed_atoms):
        key = (orig['chain'], orig['residue_num'], orig['atom_name'])
        coord_map[key] = (trans['x'], trans['y'], trans['z'])
    
    # Write output files
    print(f"Writing reference structure to: {ref_output}")
    write_transformed_structure(ref_pdb, ref_output, ref_chain, {})
    
    print(f"Writing transformed mobile structure to: {mobile_output}")
    write_transformed_structure(mobile_pdb, mobile_output, mobile_chain, coord_map)
    
    print("Superposition completed successfully!")
    return True

def main():
    parser = argparse.ArgumentParser(description='Superimpose PDB structures based on reference chains')
    
    parser.add_argument('ref_pdb', help='Reference PDB file')
    parser.add_argument('mobile_pdb', help='Mobile PDB file to align')
    parser.add_argument('ref_chain', help='Reference chain ID')
    parser.add_argument('mobile_chain', help='Mobile chain ID')
    parser.add_argument('--ref-output', default='ref_aligned.pdb',
                       help='Output file for reference structure (default: ref_aligned.pdb)')
    parser.add_argument('--mobile-output', default='mobile_aligned.pdb',
                       help='Output file for mobile structure (default: mobile_aligned.pdb)')
    parser.add_argument('-a', '--atoms', choices=['ca', 'backbone', 'all'], default='ca',
                       help='Atoms to use for alignment (default: ca)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.ref_pdb):
        print(f"Error: Reference file '{args.ref_pdb}' not found.")
        sys.exit(1)
    
    if not os.path.exists(args.mobile_pdb):
        print(f"Error: Mobile file '{args.mobile_pdb}' not found.")
        sys.exit(1)
    
    ref_chains = list_chains(args.ref_pdb)
    mobile_chains = list_chains(args.mobile_pdb)
    print(f"Chains in reference file: {', '.join(ref_chains)}")
    print(f"Chains in mobile file: {', '.join(mobile_chains)}")
    
    success = superimpose_pdb_files(
        args.ref_pdb,
        args.mobile_pdb,
        args.ref_chain,
        args.mobile_chain,
        args.ref_output,
        args.mobile_output,
        args.atoms
    )
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()