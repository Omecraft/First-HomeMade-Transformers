import torch
import torch.nn as nn

class ManualSelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(ManualSelfAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        
        assert (self.head_dim * heads == embed_size), "Embed size needs to be div by heads"
        
        # These linear layers project the input embedding into Queries, Keys, and Values
        # Note: We project to 'embed_size' and will split into 'heads' parts later
        self.values = nn.Linear(embed_size, embed_size, bias=False)
        self.keys = nn.Linear(embed_size, embed_size, bias=False)
        self.queries = nn.Linear(embed_size, embed_size, bias=False)
        
        # Final linear layer to combine the heads back together
        self.fc_out = nn.Linear(embed_size, embed_size)
    
    def forward(self, values, keys, query, mask):
        # inputs shape: (N, seq_length, embed_size)
        N = query.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]
        
        # 1. Projections
        values = self.values(values)
        keys = self.keys(keys)
        queries = self.queries(query)
        
        # 2. Split heads
        # Reshape to (N, seq_len, heads, head_dim)
        values = values.reshape(N, value_len, self.heads, self.head_dim)
        keys = keys.reshape(N, key_len, self.heads, self.head_dim)
        queries = queries.reshape(N, query_len, self.heads, self.head_dim)
        
        # 3. Valid Dot Product Attention
        # Score = Q * K_transpose
        # We want to multiply queries with keys for every batch and every head.
        # Queries: (N, query_len, heads, head_dim)
        # Keys: (N, key_len, heads, head_dim)
        # Target shape: (N, heads, query_len, key_len)
        # We use einsum for clarity on dimensions:
        # n=batch, q=query_len, k=key_len, h=heads, d=head_dim
        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])
        
        # Scale
        # Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
        energy = energy / (self.embed_size ** (1/2))
        
        # Masking (Optional for this specific task but crucial for Transformers in general)
        if mask is not None:
             energy = energy.masked_fill(mask == 0, float("-1e20"))
        
        # Attention weights
        attention = torch.softmax(energy, dim=3)
        # attention shape: (N, heads, query_len, key_len)
        
        # 4. Values aggregation
        # Weighted sum of values
        # Values: (N, value_len, heads, head_dim)
        # (N, heads, query_len, key_len) * (N, value_len, heads, head_dim) -> (N, query_len, heads, head_dim)
        # Note: key_len == value_len usually
        out = torch.einsum("nhqk,nvhd->nqhd", [attention, values])
        
        # Concatenate heads
        out = out.reshape(N, query_len, self.heads * self.head_dim)
        
        # Final linear pass
        out = self.fc_out(out)
        return out, attention

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout, forward_expansion):
        super(TransformerBlock, self).__init__()
        self.attention = ManualSelfAttention(embed_size, heads)
        
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, value, key, query, mask):
        # Self Attention + Add & Norm
        # Note: 'self.attention(...)' calls the __call__ method, which internally calls 'forward()'
        # We pass the same tensor (value, key, query) for Self-Attention.
        attention_out, attention_weights = self.attention(value, key, query, mask)
        x = self.dropout(self.norm1(attention_out + query)) # Skip connection
        
        # Feed Forward + Add & Norm
        forward = self.feed_forward(x)
        out = self.dropout(self.norm2(forward + x)) # Skip connection
        return out, attention_weights

class TitanicTransformer(nn.Module):
    def __init__(self, src_vocab_size, embed_size=32, num_layers=2, heads=4, forward_expansion=2, dropout=0.1, max_length=10):
        super(TitanicTransformer, self).__init__()
        self.embed_size = embed_size
        
        # Embedding Layer
        self.word_embedding = nn.Embedding(src_vocab_size, embed_size)
        
        # Position Embedding: Since we treat features as a sequence, order technically matters to the model
        # (Classification, Age, etc. are always in same slots). 
        # Position embeddings help the model distinguish "Token at pos 1 (Sex)" vs "Token at pos 2 (Age)"
        self.position_embedding = nn.Embedding(max_length, embed_size)
        
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    embed_size,
                    heads,
                    dropout=dropout,
                    forward_expansion=forward_expansion,
                )
                for _ in range(num_layers)
            ]
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Final classification head
        # We flatten the output (Batch, Seq_Len, Embed_Size) -> (Batch, Seq_Len * Embed_Size)
        # Because we want to use ALL info to decide if survived or not
        self.fc_out = nn.Linear(embed_size * max_length, 1)

    def forward(self, x, return_attention=False):
        N, seq_length = x.shape
        device = x.device
        
        # Create position indices [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(0, seq_length).expand(N, seq_length).to(device)
        
        # Sum word and pos embeddings
        out = self.dropout(self.word_embedding(x) + self.position_embedding(positions))
        
        attention_list = []
        
        # Pass through Transformer blocks
        for layer in self.layers:
            # Self Attention: Q, K, V are same
            out, attention_weights = layer(out, out, out, mask=None)
            attention_list.append(attention_weights)
            
        # Flatten and predict
        out_flat = out.reshape(N, -1) 
        logits = self.fc_out(out_flat)
        
        if return_attention:
            return logits, attention_list
        return logits
