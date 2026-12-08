import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn as dn
from rdkit import Chem
from rdkit.Chem import BRICS, Descriptors, rdFingerprintGenerator
from torch_scatter import scatter_max, scatter_add, scatter_mean
from torch.nn.utils.rnn import pad_sequence


class HypergraphEncoder(nn.Module):
    def __init__(self, smiles, num_hidden, num_layer, device='cuda:0'):
        super(HypergraphEncoder, self).__init__()
        self.device = device
        self.num_layer = num_layer
        self.num_hidden = num_hidden

        # two hetero graph conv layers (atom->hyper, hyper->atom)
        self.conv_layers = nn.ModuleList()
        self.ln = nn.ModuleList()
        for _ in range(self.num_layer):
            self.conv_layers.append(
                dn.HeteroGraphConv({
                ('atom', 'in', 'hyperedge'): dn.GraphConv(num_hidden, num_hidden),
                ('hyperedge', 'con', 'atom'): dn.GraphConv(num_hidden, num_hidden)
                }, aggregate='sum')
                )
            
            self.ln.append(nn.LayerNorm(num_hidden))

        self.dropout = nn.Dropout(p=0.2)

        self.hyper_mol_list = smiles_to_hypergraph(smiles)
        self.hyper_mol = dgl.batch(self.hyper_mol_list).to(self.device)

        hyper_mol_0 = self.hyper_mol_list[0]
        atom_feat_dim = hyper_mol_0.nodes['atom'].data['feat'].shape[1]
        hyperedge_feat_dim = hyper_mol_0.nodes['hyperedge'].data['feat'].shape[1]

        self.atom_proj = nn.Linear(atom_feat_dim, num_hidden)
        self.hyperedge_proj = nn.Linear(hyperedge_feat_dim, num_hidden)

        # attention config
        self.att_heads = 4
        self.att_dropout = 0.1
        self.att_head_dim = num_hidden // self.att_heads
        assert self.att_head_dim * self.att_heads == num_hidden, "num_hidden must be divisible by att_heads"
        self.q_proj = nn.Linear(num_hidden, num_hidden)
        self.k_proj = nn.Linear(num_hidden, num_hidden)
        self.v_proj = nn.Linear(num_hidden, num_hidden)

        self.out_proj = nn.Linear(num_hidden, num_hidden)

        self.mol_ln = nn.LayerNorm(num_hidden)
        self.gate_proj = nn.Linear(num_hidden * 2, num_hidden)
        self.att_dropout_layer = nn.Dropout(self.att_dropout)

    def forward(self, return_sequence):
        # hg: DGL heterograph with node types 'atom','hyperedge'
        hyper_mol = self.hyper_mol
        feats = {
            'atom': self.atom_proj(hyper_mol.nodes['atom'].data['feat']),
            'hyperedge': self.hyperedge_proj(hyper_mol.nodes['hyperedge'].data['feat'])
        }

        for c in range(self.num_layer):
            prev = feats
            feats = self.conv_layers[c](hyper_mol, feats)
            feats = {
                k: self.dropout(self.ln[c](F.relu(feats[k] + prev[k]))) 
                for k in feats.keys()
                }
            
        hyperedge_feats = feats['hyperedge']

        if return_sequence:

            batch_num_nodes = hyper_mol.batch_num_nodes('hyperedge')
            split_feats = torch.split(hyperedge_feats, batch_num_nodes.tolist())
            padded_feats = pad_sequence(split_feats, batch_first=True, padding_value=0)

            batch_size = len(split_feats)
            max_len = padded_feats.size(1)
            padding_mask = torch.ones((batch_size, max_len), dtype=torch.bool, device=self.device)

            for i, length in enumerate(batch_num_nodes):
                padding_mask[i, :length] = False

            return padded_feats, padding_mask
            
        # attention agg
        device = feats['hyperedge'].device
        sizes = [g.num_nodes('hyperedge') for g in self.hyper_mol_list]
        num_mols = len(sizes)

        mol_idx = torch.cat([torch.full((n,), i, dtype=torch.long, device=device) for i, n in enumerate(sizes)], dim=0)
        assert mol_idx.size(0) == hyperedge_feats.size(0)

        Q = self.q_proj(feats['hyperedge'])
        K = self.k_proj(feats['hyperedge'])
        V = self.v_proj(feats['hyperedge'])

        T = Q.size(0)
        h = self.att_heads
        hd = self.att_head_dim

        Qh = Q.view(T, h, hd)
        Kh = K.view(T, h, hd)
        Vh = V.view(T, h, hd)

        Kh_sum = torch.zeros((num_mols, h, hd), device=device)
        for head in range(h):
            Kh_sum[:, head, :] = scatter_add(Kh[:, head, :], mol_idx, dim=0, dim_size=num_mols)

        counts = torch.bincount(mol_idx, minlength=num_mols).view(num_mols, 1, 1).float().to(device).clamp(min=1.0)
        Kh_mean = Kh_sum / counts

        Kh_mean_per_token = Kh_mean[mol_idx]
        att_logits = (Qh * Kh_mean_per_token).sum(dim=-1) / (hd ** 0.5)

        att = torch.empty_like(att_logits)
        for head in range(h):
            logits_h = att_logits[:, head]
            group_max, _ = scatter_max(logits_h, mol_idx, dim=0, dim_size=num_mols)
            exp_logits = torch.exp(logits_h - group_max[mol_idx])
            group_sum = scatter_add(exp_logits, mol_idx, dim=0, dim_size=num_mols).clamp(min=1e-6)
            att[:, head] = exp_logits / group_sum[mol_idx]

        weighted = Vh * att.unsqueeze(-1)
        mol_feats_heads = torch.zeros((num_mols, h, hd), device=device)
        for head in range(h):
            mol_feats_heads[:, head, :] = scatter_add(weighted[:, head, :], mol_idx, dim=0, dim_size=num_mols)

        mol_feats_concat = mol_feats_heads.view(num_mols, -1)
        att_out = self.out_proj(mol_feats_concat)
        att_out = self.att_dropout_layer(att_out)

        mean_pool = scatter_mean(feats['hyperedge'], mol_idx, dim=0, dim_size=num_mols)

        gate = torch.sigmoid(self.gate_proj(torch.cat([att_out, mean_pool], dim=1)))
        mol_feats = gate * att_out + (1 - gate) * mean_pool
        mol_feats = self.mol_ln(mol_feats + mean_pool)

        return mol_feats


def get_atom_feats(atom):
    feat = [
        atom.GetAtomicNum(),
        atom.GetTotalDegree(),
        atom.GetFormalCharge(),
        int(atom.GetIsAromatic()),
        atom.GetTotalNumHs(),
        int(atom.GetHybridization()),
        atom.GetTotalValence(),
        int(atom.IsInRing())
    ]
    return feat


def get_hyperedge_feat(submol):
    """
    Morgan fingerprint 128 bits
    5 chemical descriptors
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, 
        fpSize=128,
        countSimulation=False,
        includeChirality=False,
        useBondTypes=True,
        onlyNonzeroInvariants=False,
        includeRingMembership=True,
        includeRedundantEnvironments=False
        )
    fp = gen.GetFingerprint(submol)
    fp = torch.tensor(list(fp), dtype=torch.float)
    
    desc = torch.tensor([
        submol.GetNumAtoms(),
        Descriptors.MolWt(submol),
        Descriptors.TPSA(submol),
        Descriptors.NumHAcceptors(submol),
        Descriptors.NumHDonors(submol),
    ], dtype=torch.float)

    return torch.cat([fp, desc], dim=0) # total 133 dims


# build_hypergraph
def smiles_to_hypergraph(smiles_list):
    hypergraphs = []

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f'Cannot parse SMILES: {smi}')
            continue

        num_atoms = mol.GetNumAtoms()
        atom_feats = [get_atom_feats(a) for a in mol.GetAtoms()]
        atom_feats = torch.tensor(atom_feats, dtype=torch.float)

        brics_bonds = list(BRICS.FindBRICSBonds(mol))
        bond_indices = []
        for b in brics_bonds:
            b = b[0]
            a1, a2 = b
            bond = mol.GetBondBetweenAtoms(int(a1), int(a2))
            if bond is not None:
                bond_indices.append(bond.GetIdx())

        if len(bond_indices) == 0:
            frag_atom_lists = (mol,)
            frag_atom_indices = (tuple(range(num_atoms)),)
        else:
            mol_frag = Chem.FragmentOnBonds(mol, bond_indices, addDummies=True)
            frag_atom_lists = Chem.GetMolFrags(mol_frag, asMols=True, sanitizeFrags=True)
            frag_atom_indices = Chem.GetMolFrags(mol_frag, asMols=False, sanitizeFrags=True)

        hyperedge_src = []
        hyperedge_dst = []
        hyperedge_feats = []

        for he_idx, (submol, atom_indices) in enumerate(zip(frag_atom_lists, frag_atom_indices)):
            submol = Chem.DeleteSubstructs(submol, Chem.MolFromSmiles("*"))
            submol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(submol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL & ~Chem.SanitizeFlags.SANITIZE_KEKULIZE)
            feat = get_hyperedge_feat(submol)
            hyperedge_feats.append(feat)

            real_indices = [i for i in atom_indices if i < num_atoms]
            for atom_idx in real_indices:
                hyperedge_src.append(atom_idx)
                hyperedge_dst.append(he_idx)
        
        hyperedge_src = torch.tensor(hyperedge_src)
        hyperedge_dst = torch.tensor(hyperedge_dst)
        hyperedge_feats = torch.stack(hyperedge_feats, dim=0)

        g = dgl.heterograph({
            ('atom', 'in', 'hyperedge'): (hyperedge_src, hyperedge_dst),
            ('hyperedge', 'con', 'atom'): (hyperedge_dst, hyperedge_src)
        })
        g.nodes['atom'].data['feat'] = atom_feats
        g.nodes['hyperedge'].data['feat'] = hyperedge_feats
        
        hypergraphs.append(g)

    return hypergraphs

