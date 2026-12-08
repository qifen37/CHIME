import torch
import torch.nn as nn
import torch.nn.functional as F


class VisualizableDecoderLayer(nn.TransformerDecoderLayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attn_weights = None

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None, **kwargs):
        
        # Self-Attention
        tgt2 = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # Cross-Attention
        tgt2, weights = self.multihead_attn(
            tgt, memory, memory, attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            need_weights=True,
            average_attn_weights=False
        )
        
        self.attn_weights = weights.detach().cpu() 

        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # Feed Forward
        if hasattr(self, "linear1"):
            tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        else:
             tgt2 = self._ff_block(tgt)
             
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt


class SubstructureInteraction(nn.Module):
    def __init__(self, hidden_dim, nhead=4, num_layers=1, dropout=0.1):
        super(SubstructureInteraction, self).__init__()
        
        self.hidden_dim = hidden_dim
        
        self.kg_fusion = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm_fusion = nn.LayerNorm(hidden_dim)

        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=nhead, 
                                                   dim_feedforward=hidden_dim*2, 
                                                   dropout=dropout, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.att_pool = nn.Linear(hidden_dim, 1)

    def context_injection(self, seq_feats, kg_emb):
        kg_expanded = self.kg_fusion(kg_emb).unsqueeze(1)
        out = seq_feats + kg_expanded
        return self.layer_norm_fusion(out)

    def attention_pooling(self, seq_feats, mask):
        scores = self.att_pool(seq_feats).squeeze(-1)
        scores = scores.masked_fill(mask, -1e9)
        
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        
        pooled = torch.sum(seq_feats * weights, dim=1)
        return pooled

    def forward(self, seq_a, mask_a, kg_a, seq_b, mask_b, kg_b):
        seq_a = self.context_injection(seq_a, kg_a)
        seq_b = self.context_injection(seq_b, kg_b)

        feat_a_guided = self.transformer_decoder(
            tgt=seq_a, 
            memory=seq_b,
            tgt_key_padding_mask=mask_a,
            memory_key_padding_mask=mask_b
        )
        
        feat_b_guided = self.transformer_decoder(
            tgt=seq_b, 
            memory=seq_a,
            tgt_key_padding_mask=mask_b,
            memory_key_padding_mask=mask_a
        )

        out_a = self.attention_pooling(feat_a_guided, mask_a)
        out_b = self.attention_pooling(feat_b_guided, mask_b)

        return out_a, out_b