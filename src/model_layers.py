import torch
from torch import Tensor
import lightning as L
from typing import Any, cast
from torch.nn import Linear, Sequential, ModuleList
from torch_geometric.nn.norm import LayerNorm
from torch_geometric.nn.sequential import Sequential as SequentialGNN
from torch_geometric.utils import to_dense_batch
from torch_geometric.nn import (
    GATv2Conv,
    GINEConv,
    GENConv,
    GCNConv,
    TransformerConv
)
from torch_geometric.nn.pool import global_max_pool, global_mean_pool, global_add_pool


class Attention(torch.nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.att = torch.nn.MultiheadAttention(
            embed_dim=dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.q = torch.nn.Linear(dim, dim)
        self.k = torch.nn.Linear(dim, dim)
        self.v = torch.nn.Linear(dim, dim)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        attn_output = self.att(q, k, v, attn_mask=mask, need_weights=False)[0]
        return attn_output


class FeedForward(torch.nn.Sequential):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__(
            torch.nn.Linear(dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
        )


class TransformerBlock(torch.nn.Module):
    def __init__(self, attn_emb_size: int, n_heads: int, dropout_rate: float):
        super().__init__()
        self.no1 = torch.nn.LayerNorm(attn_emb_size)
        self.attention = Attention(
            attn_emb_size, n_heads=n_heads, dropout=dropout_rate)
        self.no2 = torch.nn.LayerNorm(attn_emb_size)
        self.ff = FeedForward(
            attn_emb_size, attn_emb_size, dropout=dropout_rate)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        x = self.no1(x)
        x = x + self.attention(x, mask)
        x = self.no2(x)
        x = x + self.ff(x)
        return x


def GNN_block(
        type: str, in_ch: int, out_ch: int, att_heads: int, dropout: float, edge_dim: int, concat: bool) -> Any:
    if type == "gat":
        return GATv2Conv(in_ch, out_ch, heads=att_heads, dropout=dropout, edge_dim=edge_dim, concat=concat)
    elif type == "gcn":
        return GCNConv(in_ch, out_ch)
    elif type == "gine":
        return GINEConv(nn=Sequential(Linear(in_ch, out_ch)), train_eps=True, edge_dim=edge_dim)
    elif type == "gen":
        return GENConv(in_ch, out_ch)
    elif type == "gtrans":
        return TransformerConv(in_ch, out_ch, heads=att_heads, dropout=dropout, edge_dim=edge_dim, concat=False)
    else:
        raise NotImplementedError("Ivalid layer type.")


class GraphEncoder(torch.nn.Module):
    def __init__(self,
                 feature_size: int,
                 embedding_size: int,
                 attention_heads: int,
                 layers: int,
                 dropout_rate: float,
                 edge_dim: int,
                 residual_interval: int,
                 layer_type: str,
                 dft_features: list) -> None:
        self.residual_interval = residual_interval     
        self.dft_feature_size = len(dft_features) if dft_features else 0
        self.dft_features = dft_features
        super(GraphEncoder, self).__init__()

        self.gnn_layers = ModuleList([])

        dft_node_dim = 0
        dft_glob_dim = 0
        dft_edge_dim = 0
        if self.dft_features:
            dft_node_dim = len([f for f in dft_features if "node" in f])
            dft_glob_dim = len([f for f in dft_features if "global" in f])
            dft_edge_dim = len([f for f in dft_features if "edge" in f])
        for i in range(layers):
            input_dim = feature_size + dft_node_dim + dft_glob_dim if i == 0 else embedding_size
            residual_inp = embedding_size if i % residual_interval == 0 and i > 0 else 0
            gnn_block = cast(torch.nn.Module, GNN_block(type=layer_type,
                                                        in_ch=input_dim + residual_inp,
                                                        out_ch=embedding_size,
                                                        att_heads=attention_heads,
                                                        dropout=dropout_rate,
                                                        edge_dim=edge_dim + dft_edge_dim,
                                                        concat=False))
            self.gnn_layers.append(SequentialGNN("x, edge_index, edge_attr",
                                                [(gnn_block, "x, edge_index, edge_attr -> x"),
                                                  torch.nn.Dropout(p=dropout_rate),
                                                  LayerNorm(embedding_size),
                                                  torch.nn.LeakyReLU(inplace=True)]))

    def forward(self, batch: Tensor, selector: str = "") -> Tensor:
        h = batch[f"x{selector}"]
        edge_index = batch[f"edge_index{selector}"].long()
        edge_features = batch[f"edge_attr{selector}"]

        if self.dft_features:
            # Build graph features (repeat for each atom)
            dft_global_feats = torch.concat([batch[f].unsqueeze(-1) for f in self.dft_features if "global" in f], axis=1)
            repeats = torch.Tensor([x - batch.x_ptr[i] for i, x in enumerate(batch.x_ptr[1:])]).long().to(batch.x.device)
            dft_global_repeated = torch.repeat_interleave(dft_global_feats, repeats, dim=0)
            # Build node features
            dft_node_feats = torch.concat([batch[f].unsqueeze(-1) for f in self.dft_features if "node" in f], axis=1)
            # Build edge features
            dft_edge_feats = torch.concat([batch[f].unsqueeze(-1) for f in self.dft_features if "edge" in f], axis=1)
            # Concat features
            h = torch.concatenate([h, dft_node_feats, dft_global_repeated], axis=1)
            edge_features = torch.concatenate([edge_features, dft_edge_feats], axis=1)
        else:
            dft_node_feats = torch.empty((h.shape[0], 0)).to(h.device)
            dft_global_repeated = torch.empty((h.shape[0], 0)).to(h.device)
            
        # Iteratively update embeddings
        h_stored = None
        h_out = None
        for i, layer in enumerate(self.gnn_layers):
            if i > 0 and i % self.residual_interval == 0:
                h_stored = h_stored if torch.is_tensor(h_stored) else h_out.clone()
                h = torch.cat([h_out, h_stored], axis=1)
                h_stored = h_out.clone()
            else:
                if torch.is_tensor(h_out):
                    h = h_out
            h_out = layer(h, edge_index, edge_features)
        return h_out



class SequentialFeedForward(Sequential):
    """
    Module stacking several dense layers with
    layer normalization, dropout and a configurable
    activation function.
    """
    def __init__(self, dim: int, hidden_dim: int, out_dim: int, 
                 dropout: float = 0.0, layers: float = 3, activation_func: str = "gelu"):
        modules = []
        for i in range(layers):
            # Linear layer
            if i == 0:
                modules.append(Linear(dim, hidden_dim))
            elif i == layers - 1:
                modules.append(Linear(hidden_dim, out_dim))
            else:
                modules.append(torch.nn.LayerNorm(hidden_dim))
                modules.append(Linear(hidden_dim, hidden_dim))
            if i != layers - 1:
                # Activation function
                if activation_func == "gelu":
                    modules.append(torch.nn.GELU())
                elif activation_func == "relu":
                    modules.append(torch.nn.ReLU())
                elif activation_func == "leaky_relu":
                    modules.append(torch.nn.LeakyReLU())
                modules.append(torch.nn.Dropout(dropout))
        super().__init__(*modules)



class FeedForwardReadout(torch.nn.Module):
    """
    Readout module used for model output.
    """
    def __init__(self, input_size: int,
                       embedding_size: int,
                       targets: list,
                       loss: str,
                       bins: int,
                       layers: int,
                       dropout_rate: float,
                       activation_func: str) -> None:
        super().__init__()
        if loss == "crps" or loss == "cross_entropy":
            out_dim = bins * len(targets)
        else:
            out_dim = len(targets)

        self.out = SequentialFeedForward(dim=input_size, 
                                         hidden_dim=embedding_size, 
                                         out_dim=out_dim, 
                                         dropout=dropout_rate, 
                                         layers=layers, 
                                         activation_func=activation_func)
    def forward(self, h):
        return self.out(h)


class SimplePooling(torch.nn.Module):
    """
    Simple Pooling Head using mean/max aggregation on 
    node embeddings along with a subsequent dense layer 
    to merge solute and solvent into the original shape.
    """
    def __init__(self,
                 embedding_size: int,
                 pooling_func: str = "mean") -> None:
        super(SimplePooling, self).__init__()
        if pooling_func == "mean":
            self.pooling_func = global_mean_pool
        elif pooling_func == "max":
            self.pooling_func = global_max_pool
        elif pooling_func == "sum":
            self.pooling_func = global_add_pool

        # Solute embedding, solvent embedding, temperature
        dense_input = embedding_size*2 + 1 
        self.out = Linear(dense_input, embedding_size)
        
    def forward(self, h_solute, h_solvent, batch) -> Tensor:
        h_solute_agg = self.pooling_func(h_solute, batch.x_batch)
        h_solvent_agg = self.pooling_func(h_solvent, batch.x_solv_batch)
        temp = batch.temp.reshape((-1, 1))
        h = torch.cat([h_solute_agg, h_solvent_agg, temp], axis=1)                   
        return self.out(h)


class AttentionPooling(torch.nn.Module):
    """
    Attention-based pooling module using a learnable
    classification token to extract a global representation.
    """
    def __init__(self,
                 embedding_size: int,
                 layers: int,
                 attention_heads: int,
                 dropout_rate: float) -> None:
        super(AttentionPooling, self).__init__()
        self.attn_layers = torch.nn.ModuleList([])
        dense_input = embedding_size + 2 # identifier, temperature
        self.embed = Linear(dense_input, embedding_size)
        for _ in range(layers):
            self.attn_layers.append(TransformerBlock(embedding_size, 
                                                     attention_heads, 
                                                     dropout_rate))
        token_size = embedding_size + 2 # Id and temp
        self.cls_token = torch.nn.Parameter(torch.rand(1, token_size))


    def build_attention_mask(self, h_sol_emb, h_solv_emb, batch):
        stacked = torch.cat([h_sol_emb, h_solv_emb], axis=0)

        stackable_cls = []
        attention_masks = []
        cls_token_indices = []
        for idx in range(batch["batch"].max() + 1):
            start = batch.x_ptr[idx] + batch.x_solv_ptr[idx] + 1 * idx
            end = batch.x_ptr[idx+1] + batch.x_solv_ptr[idx+1] + 1 * (idx+1)
            cls_token_indices.append(end - 1)
            h_cls = torch.cat([stacked[start:end], self.cls_token])
            stackable_cls.append(h_cls)
            attention_masks.append(torch.ones((h_cls.shape[0], h_cls.shape[0])).bool())

        attention_mask = torch.block_diag(*attention_masks).to(batch.x.device)
        stacked_cls = torch.cat(stackable_cls, axis=0).to(batch.x.device)
        return stacked_cls, attention_mask, torch.Tensor(cls_token_indices).long()

    def forward(self, h_solute, h_solvent, batch) -> Tensor:
        # Add encoding to distinguish graph types
        solute_id = torch.zeros((h_solute.shape[0], 1)).to(batch.x.device)
        solvent_id = torch.ones((h_solvent.shape[0], 1)).to(batch.x.device)

        # Add temperature as feature
        repeats = torch.Tensor([batch.x_ptr[i+1] - batch.x_ptr[i] for i in range(len(batch.x_ptr) - 1)])\
                               .int().to(batch.x.device)
        temp_repeats_solute = torch.repeat_interleave(batch.temp, repeats).reshape((-1, 1))
        repeats = torch.Tensor([batch.x_solv_ptr[i+1] - batch.x_solv_ptr[i] for i in range(len(batch.x_solv_ptr) - 1)])\
                               .int().to(batch.x.device)
        temp_repeats_solvent = torch.repeat_interleave(batch.temp, repeats).reshape((-1, 1))
        h_sol_emb = torch.cat([h_solute, solute_id, temp_repeats_solute], axis=1)
        h_solv_emb = torch.cat([h_solvent, solvent_id, temp_repeats_solvent], axis=1)

        # Add CLS token, build attention mask ect.
        h_stacked, att_mask, cls_token_indices = self.build_attention_mask(h_sol_emb, h_solv_emb, batch)
               
        # Send through embedding layer
        h_in = self.embed(h_stacked)

        # Send through transformer layers
        for layer in self.attn_layers:
            h_in = layer(h_in, att_mask)       

        return h_in[cls_token_indices]
    

class EmbeddingTransformer(torch.nn.Module):
    def __init__(self, embedding_size: int, attention_heads: int, 
                 dropout_rate: float, num_layers: int = 2):
        super().__init__()
        self.transformer_layers = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(
                d_model=embedding_size,
                nhead=attention_heads,
                dim_feedforward=embedding_size*4,
                dropout=dropout_rate,
                batch_first=True
            ),
            num_layers=num_layers
        )
    
    def forward(self, node_embeddings: Tensor, batch: Tensor) -> Tensor:
        # Convert to dense batch (handles padding automatically)
        x_dense, mask = to_dense_batch(node_embeddings, batch.batch)
        
        # Create attention mask where 0 means attend, -inf means don't attend
        batch_size, max_nodes = mask.shape
        attention_mask = ~mask.unsqueeze(1).expand(batch_size, max_nodes, max_nodes)
        attention_mask = attention_mask.float().masked_fill(attention_mask, float('-inf'))
        
        # Apply transformer - PyTorch's native implementation
        out_dense = self.transformer_layers(x_dense, src_key_padding_mask=~mask)
        
        # Convert back to sparse format
        out = out_dense[mask]
        return out