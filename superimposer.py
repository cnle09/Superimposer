import sys
import os
import numpy as np
from typing import List, Tuple, Optional, Dict
import argparse

def read_pdb_atoms(pdb_file: str, chain_id: str = None) -> List[Dict]:
    """
    Read ATOM records from a PDB file, optionally filtering by chain
    
    Parameters:
    pdb_file: Path to PDB file
    chain_id: Chain ID to filter (None for all chains)
    
    Returns:
    List of atom dictionaries
    """
    atoms = []
    
    try:
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith('ATOM'):
                    if len(line) >= 54:  # Ensure line is long enough
                        atom_chain = line[21]
                        
                        # Skip if chain filter is specified and doesn't match
                        if chain_id is not None and atom_chain != chain_id:
                            continue
                        
                        # Skip water molecules
                        residue_name = line[17:20].strip()
                        if residue_name in ['HOH', 'WAT', 'H2O']:
                            continue
                        
                        # Parse atom information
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
    """
    Simple sequence alignment based on residue numbers
    Returns indices of matching residues
    """
    # Get residue sequences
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
    
    # Find common residue numbers
    common_residues = set(residues1.keys()) & set(residues2.keys())
    common_residues = sorted(common_residues)
    
    # Get indices of atoms for common residues
    indices1 = []
    indices2 = []
    
    for res_num in common_residues:
        # Find atoms for this residue
        res_atoms1 = [i for i, atom in enumerate(atoms1) if atom['residue_num'] == res_num]
        res_atoms2 = [i for i, atom in enumerate(atoms2) if atom['residue_num'] == res_num]
        
        indices1.extend(res_atoms1)
        indices2.extend(res_atoms2)
    
    return indices1, indices2

def kabsch_algorithm(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Kabsch algorithm for optimal superposition
    
    Parameters:
    P: Reference coordinates (N x 3)
    Q: Coordinates to align (N x 3)
    
    Returns:
    R: Rotation matrix
    t: Translation vector
    rmsd: Root mean square deviation
    """
    # Center the coordinates
    centroid_P = np.mean(P, axis=0)
    centroid_Q = np.mean(Q, axis=0)
    
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q
    
    # Compute covariance matrix
    H = Q_centered.T @ P_centered
    
    # SVD decomposition
    U, S, Vt = np.linalg.svd(H)
    
    # Compute rotation matrix
    R = Vt.T @ U.T
    
    # Ensure proper rotation (det(R) = 1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # Compute translation
    t = centroid_P - R @ centroid_Q
    
    # Apply transformation to Q
    Q_aligned = (R @ Q.T).T + t
    
    # Compute RMSD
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
    
    # Update coordinates (positions 30-54)
    new_line = (line[:30] + 
                f"{x:8.3f}" + 
                f"{y:8.3f}" + 
                f"{z:8.3f}" + 
                line[54:])
    
    return new_line

def superimpose_pdb_files(ref_pdb: str, mobile_pdb: str, ref_chain: str, mobile_chain: str, 
                         output_file: str, alignment_atoms: str = 'ca'):
    """
    Superimpose two PDB files based on specified chains
    
    Parameters:
    ref_pdb: Reference PDB file
    mobile_pdb: Mobile PDB file to be aligned
    ref_chain: Chain ID in reference file
    mobile_chain: Chain ID in mobile file
    output_file: Output file for superimposed structure
    alignment_atoms: Type of atoms to use for alignment ('ca', 'backbone', 'all')
    """
    
    print(f"Reading reference structure: {ref_pdb}, chain {ref_chain}")
    ref_atoms = read_pdb_atoms(ref_pdb, ref_chain)
    
    print(f"Reading mobile structure: {mobile_pdb}, chain {mobile_chain}")
    mobile_atoms = read_pdb_atoms(mobile_pdb, mobile_chain)
    
    if not ref_atoms or not mobile_atoms:
        print("Error: Could not read atoms from one or both files")
        return False
    
    print(f"Reference atoms: {len(ref_atoms)}")
    print(f"Mobile atoms: {len(mobile_atoms)}")
    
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
    
    print(f"Alignment atoms - Reference: {len(ref_align_atoms)}, Mobile: {len(mobile_align_atoms)}")
    
    # Align sequences
    ref_indices, mobile_indices = align_sequences_simple(ref_align_atoms, mobile_align_atoms)
    
    if not ref_indices or not mobile_indices:
        print("Error: No common residues found for alignment")
        return False
    
    print(f"Common atoms for alignment: {len(ref_indices)}")
    
    # Extract coordinates for alignment
    ref_coords = np.array([[ref_align_atoms[i]['x'], ref_align_atoms[i]['y'], ref_align_atoms[i]['z']] 
                          for i in ref_indices])
    mobile_coords = np.array([[mobile_align_atoms[i]['x'], mobile_align_atoms[i]['y'], mobile_align_atoms[i]['z']] 
                             for i in mobile_indices])
    
    # Perform Kabsch alignment
    print("Performing superposition...")
    R, t, rmsd = kabsch_algorithm(ref_coords, mobile_coords)
    
    print(f"RMSD after alignment: {rmsd:.3f} Å")
    
    # Read all lines from mobile PDB
    mobile_lines = read_all_pdb_lines(mobile_pdb)
    
    # Read all atoms from mobile PDB (all chains)
    all_mobile_atoms = read_pdb_atoms(mobile_pdb)
    
    # Transform all mobile atoms
    transformed_atoms = transform_coordinates(all_mobile_atoms, R, t)
    
    # Create mapping from original to transformed coordinates
    coord_map = {}
    for orig, trans in zip(all_mobile_atoms, transformed_atoms):
        key = (orig['chain'], orig['residue_num'], orig['atom_name'])
        coord_map[key] = (trans['x'], trans['y'], trans['z'])
    
    # Write output file
    print(f"Writing superimposed structure to: {output_file}")
    
    with open(output_file, 'w') as f:
        # Write reference structure first
        with open(ref_pdb, 'r') as ref_file:
            for line in ref_file:
                f.write(line)
        
        # Add separator comment
        f.write("REMARK   SUPERIMPOSED STRUCTURE BELOW\n")
        
        # Write transformed mobile structure
        for line in mobile_lines:
            if line.startswith('ATOM'):
                try:
                    # Parse line to get chain, residue, atom info
                    chain = line[21]
                    residue_num = int(line[22:26].strip())
                    atom_name = line[12:16].strip()
                    
                    key = (chain, residue_num, atom_name)
                    if key in coord_map:
                        x, y, z = coord_map[key]
                        new_line = update_pdb_line_coordinates(line, x, y, z)
                        f.write(new_line + '\n')
                    else:
                        f.write(line + '\n')
                except:
                    f.write(line + '\n')
            elif not line.startswith('END'):
                f.write(line + '\n')
        
        f.write("END\n")
    
    print("Superposition completed successfully!")
    return True

def list_chains(pdb_file: str):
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
        return set()
    
    return sorted(chains)

def main():
    parser = argparse.ArgumentParser(description='Superimpose PDB structures based on reference chains')
    
    parser.add_argument('ref_pdb', help='Reference PDB file')
    parser.add_argument('mobile_pdb', help='Mobile PDB file to align')
    parser.add_argument('ref_chain', help='Reference chain ID')
    parser.add_argument('mobile_chain', help='Mobile chain ID')
    parser.add_argument('-o', '--output', default='superimposed.pdb', 
                       help='Output file name (default: superimposed.pdb)')
    parser.add_argument('-a', '--atoms', choices=['ca', 'backbone', 'all'], default='ca',
                       help='Atoms to use for alignment (default: ca)')
    parser.add_argument('--list-chains', nargs=1, metavar='PDB_FILE',
                       help='List chains in a PDB file')
    
    args = parser.parse_args()
    
    # Handle chain listing
    if args.list_chains:
        pdb_file = args.list_chains[0]
        chains = list_chains(pdb_file)
        print(f"Chains in {pdb_file}: {', '.join(chains) if chains else 'None found'}")
        return
    
    # Validate input files
    if not os.path.exists(args.ref_pdb):
        print(f"Error: Reference file '{args.ref_pdb}' not found.")
        sys.exit(1)
    
    if not os.path.exists(args.mobile_pdb):
        print(f"Error: Mobile file '{args.mobile_pdb}' not found.")
        sys.exit(1)
    
    # List available chains
    print(f"Chains in reference file: {', '.join(list_chains(args.ref_pdb))}")
    print(f"Chains in mobile file: {', '.join(list_chains(args.mobile_pdb))}")
    
    # Perform superposition
    success = superimpose_pdb_files(
        args.ref_pdb, 
        args.mobile_pdb, 
        args.ref_chain, 
        args.mobile_chain,
        args.output, 
        args.atoms
    )
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()