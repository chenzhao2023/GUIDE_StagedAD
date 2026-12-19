import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
#c for number of classes
#alpha for Dirichlet parameters where all elements are having value of false evidence

def KL(alpha, c):
    #beta is non-informative uniform Dirichlet prior
    beta = torch.ones((1, c)).cuda()
    
    #S_alpha is d_i, sum of all the alpha parameters for each sample where true evidence is 1
    S_alpha = torch.sum(alpha, dim=1, keepdim=True)
    #S_beta is sum of all the beta parameters for each sample in this case is c
    S_beta = torch.sum(beta, dim=1, keepdim=True)

    #eq.9 
    #base on ln(A/(B*C)) = lnA - lnB - lnC)

    #this part mean eq 9 numerator - eq 9 second dinominator part 
    lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)

    # this part mean eq 9 first denominator part which is the K part.
    #the first part will be a non-informative prior where after lgamma it will be 0
    #second part is torch.lgamma(S_beta) is the sum of all beta parameters then lgamma
    #this term is a constant cause beta is dependent on c only.
    lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)
    
    #digamma of S_alpha
    dg0 = torch.digamma(S_alpha)

    #digamma of alpha
    dg1 = torch.digamma(alpha)

    #torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) second part
    #+ lnB + lnB_uni first part
    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni

    return kl



def ce_loss(p, alpha, c, global_step, annealing_step):
    # S is the total Dirichlet parameter (sum of all dirichlet parameters alpha)
    S = torch.sum(alpha, dim=1, keepdim=True)
    E = alpha - 1
    label = F.one_hot(p, num_classes=c)

    #eq. 8
    A = torch.sum(label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)

    
    annealing_coef = min(1, global_step / annealing_step)

    #calculate a dirichlet parameter with evidence only for non-target classes
    #E is the evidence vector
    #label is the one-hot encoded ground truth
    #if label is 1 (target class), then alp = 1
    #if label is 0 (non-target class), then
    #alp = E + 1
    alp = E * (1 - label) + 1


    #anneling coefficient increases linearly from 0 to 1
    B = annealing_coef * KL(alp, c)

    #A is the cross entropy loss term
    #B is the KL divergence term
    return (A + B)

class UDD(nn.Module):
    #views: number of views
    #classes: number of classes
    #classifier_dims: list of classifier dimensions for each view 
    #In this example is args.dims =  [[2000, 800, 400], [2000, 800, 400], [548, 128]]
    #lambda_epochs: number of epochs for annealing
    def __init__(self, classes, dim, depth, heads, lambda_epochs=1, seq_len=128, patch_size=16, dropout_rate=0, attention_dropout=0):
        super(UDD, self).__init__()
        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.MultiStreamTransformer = MultiHead_CrossAttention(seq_len=seq_len, 
                                                                patch_size=patch_size, 
                                                                dim=dim, 
                                                                depth=depth, 
                                                                heads=heads, 
                                                                num_classes=classes,
                                                                dropout_rate=dropout_rate,
                                                                attention_dropout=attention_dropout)

    #Combine the evidences from multiple views using Dempster-Shafer theory
    #alpha: dict of dirichlet parameters from each view
    #alpha[v]: dirichlet parameters from view v
    def DS_Combin(self, alpha):
 
        #If only one view, return its alpha and uncertainty
        if len(alpha) == 1:
            u_a = self.classes/torch.sum(alpha[0], dim=1, keepdim=True)
            return alpha[0], u_a

        #If multiple views, combine them iteratively
        for v in range(len(alpha)-1):
            if v == 0:
                alpha_a, u_a = self.DS_Combin_two(alpha[0], alpha[1])
            else:
                alpha_a, u_a = self.DS_Combin_two(alpha_a, alpha[v+1])
        return alpha_a, u_a

    
    def DS_Combin_two(self, alpha1, alpha2):
        alpha = dict()
        alpha[0], alpha[1] = alpha1, alpha2
        b, S, E, u = dict(), dict(), dict(), dict()
        #this part compute evidence vector E, Dirichlet sum S, belief mass b, and uncertainty mass u for each view
        for v in range(2):
            S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
            E[v] = alpha[v] - 1
            b[v] = E[v] / (S[v].expand(E[v].shape))
            u[v] = self.classes / S[v]

        # Dempster-Shafer combination

        #multiply both b vectors 
        bb = torch.bmm(b[0].view(-1, self.classes, 1), b[1].view(-1, 1, self.classes))

        #expand u vectors to match b shape for multiplication
        uv1_expand = u[1].expand(b[0].shape)

        #multiply u of view 1 with b of view 0
        bu = torch.mul(b[0], uv1_expand)

        #expand u of view 0 to match b shape for multiplication
        uv_expand = u[0].expand(b[0].shape)

        #multiply u of view 0 with b of view 1
        ub = torch.mul(b[1], uv_expand)

        #compute the conflict mass C
        #bb is the matrix of B1i * B2j elements
        bb_sum = torch.sum(bb, dim=(1, 2), out=None)

        #bb diag get B1i + B2j elements in the diagonal of the matrix 
        bb_diag = torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)

        #get conflict mass C
        C = bb_sum - bb_diag

        #torch.mul(b[0], b[1]) is already computed by bb_diag no idea why we use it again

        b_a = (torch.mul(b[0], b[1]) + bu + ub) / ((1 - C).view(-1, 1).expand(b[0].shape))
        #this mean mutiply u will lower the uncertainty, more view lower uncertainty
        u_a = torch.mul(u[0], u[1]) / ((1 - C).view(-1, 1).expand(u[0].shape))

        #bring it back to Dirichlet parameters

        #u = K/S, S = K/u
        S_a = self.classes / u_a

        #S exanded to match b_a shape for multiplication
        #b_k = E_k / S => E_k = b_k * S
        e_a = torch.mul(b_a, S_a.expand(b_a.shape))
        #alpha_a = E_a + 1
        alpha_a = e_a + 1

        #Return combined Dirichlet parameters and uncertainty mass
        return alpha_a, u_a

    def forward(self, X, y, global_step, mask=None):

        #base on how many views infer the evidence from each view
        evidence = self.infer(X, mask)

        '''
        if self.training and global_step % 100 == 0:
            print(f"--- Evidence Integrity Check (Step {global_step}) ---")
            for v_idx in range(len(X)):
                # Calculate the sum of evidence for all samples in this modality
                e_sum = evidence[v_idx].sum().item()
                status = "Masked" if not mask[v_idx] else "Active"
                print(f"View {v_idx} ({status}): Total Evidence = {e_sum:.4f}")
        '''

        loss = 0
        alpha_all = dict() 
        alpha_for_combin = dict() 

        for v_num in range(len(X)):
            current_alpha = evidence[v_num] + 1
            alpha_all[v_num] = current_alpha
            
            if mask is None or mask[v_num]:
                loss += ce_loss(y, current_alpha, self.classes, global_step, self.lambda_epochs)
                alpha_for_combin[len(alpha_for_combin)] = current_alpha
        alpha_a, u_a = self.DS_Combin(alpha_for_combin)

        evidence_a = alpha_a - 1
        loss += ce_loss(y, alpha_a, self.classes, global_step, self.lambda_epochs)
        loss = torch.mean(loss)
        return evidence, evidence_a, loss, u_a
    
    
#infer need to change 
    def infer(self, input, mask=None):
        e1, e2, e3 = self.MultiStreamTransformer(*input, mask=mask)
        evidence = {0: e1, 1: e2, 2: e3}
        return evidence






#=====================================================================================================
# helpers

def posemb_sincos_1d(patches, temperature = 10000, dtype = torch.float32):
    _, n, dim, device, dtype = *patches.shape, patches.device, patches.dtype

    n = torch.arange(n, device = device)
    assert (dim % 2) == 0, 'feature dimension must be multiple of 2 for sincos emb'
    omega = torch.arange(dim // 2, device = device) / (dim // 2 - 1)
    omega = 1. / (temperature ** omega)

    n = n.flatten()[:, None] * omega[None, :]
    pe = torch.cat((n.sin(), n.cos()), dim = 1)
    return pe.type(dtype)

# classes

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)
    
    
class Global_Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, attention_dropout=0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim) 
        self.norm3 = nn.LayerNorm(dim) 

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False) 
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.attention_dropout = nn.Dropout(attention_dropout)
        self.heads = heads
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        
    def forward(self, x1, x2, x3, mask=None):
        x1 = self.norm1(x1)
        x2 = self.norm2(x2)
        x3 = self.norm3(x3)

        q = self.to_q(x1)

        context = torch.cat([x1, x2, x3], dim=1)  

        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), (q, k, v))
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        if mask is not None:
                    # mask is a list like [True, False, False]
                    # We need to construct an attention mask matrix corresponding to context (x1+x2+x3)
                    n_tokens = x1.shape[1]
                    # The mask logic here corresponds to the concatenation order of context
                    # Only when the corresponding modality is False, set that part of dots to a very small value
                    m_tensor = []
                    for m_flag in mask:
                        val = 0.0 if m_flag else -1e9 
                        m_tensor.append(torch.full((1, 1, 1, n_tokens), val, device=dots.device))
                    
                    mask_value = torch.cat(m_tensor, dim=-1) # (1, 1, 1, total_tokens)
                    dots = dots + mask_value # The weights of the masked modalities will become 0

        attn = dots.softmax(dim = -1)
        attn = self.attention_dropout(attn)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')

        return self.to_out(out)

class MultiStreamTransformer(nn.Module):
    def __init__(self, dim, depth, heads, attention_dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            # Each layer contains: 1->2 cross, 2->3 cross, 3->1 cross
            self.layers.append(nn.ModuleList([
                Global_Attention(dim, heads = heads, dim_head = dim // heads, attention_dropout=attention_dropout), # Interaction 1
                Global_Attention(dim, heads = heads, dim_head = dim // heads, attention_dropout=attention_dropout), # Interaction 2
                Global_Attention(dim, heads = heads, dim_head = dim // heads, attention_dropout=attention_dropout), # Interaction 3
                FeedForward(dim, dim * 4, attention_dropout)   # The FF here can be shared or independent
            ]))

    def forward(self, x1, x2, x3, mask=None):
        if mask is None:
            mask = [True, True, True]
        m1, m2, m3 = mask
        for ca1, ca2, ca3, ff in self.layers:
            # 1. Buffer the current layer's input first
            prev_x1, prev_x2, prev_x3 = x1, x2, x3
            
            # 2. Interact simultaneously to ensure fairness
            x1 = ca1(prev_x1, prev_x2, prev_x3, mask=[m1, m2, m3]) + prev_x1
            
            # ca2 input order: x2, x3, x1 -> mask order: [m2, m3, m1]
            x2 = ca2(prev_x2, prev_x3, prev_x1, mask=[m2, m3, m1]) + prev_x2
            
            # ca3 input order: x3, x1, x2 -> mask order: [m3, m1, m2]
            x3 = ca3(prev_x3, prev_x1, prev_x2, mask=[m3, m1, m2]) + prev_x3
            
            # 3. Independent feedforward
            x1 = ff(x1) + x1
            x2 = ff(x2) + x2
            x3 = ff(x3) + x3
            
        return x1, x2, x3


    
    
class MultiHead_CrossAttention(nn.Module):
    def __init__(self, *, seq_len, patch_size, num_classes, dim, depth, heads, dropout_rate, attention_dropout):
        super().__init__()

        assert seq_len % patch_size == 0, 'Sequence length must be divisible by patch size.'
        num_patches = seq_len // patch_size
        patch_dim = patch_size
        
        self.eeg_embed = nn.Sequential(
                    Rearrange('b c (n p) -> b n (p c)', p = patch_size, c = 1),
                    nn.Linear(patch_dim, dim), nn.LayerNorm(dim)
                )            
        
        self.eog_embed = nn.Sequential(
                    Rearrange('b c (n p) -> b n (p c)', p = patch_size, c = 1),
                    nn.Linear(patch_dim, dim), nn.LayerNorm(dim)
                )     

        self.emg_embed = nn.Sequential(
                    Rearrange('b c (n p) -> b n (p c)', p = patch_size, c = 1),
                    nn.Linear(patch_dim, dim), nn.LayerNorm(dim)
                )
        
        self.MultiStreamTransformer = MultiStreamTransformer(dim, depth, heads,attention_dropout=attention_dropout)

        self.modal_embed = nn.Parameter(torch.randn(3, 1, dim))

        self.eeg_head = nn.Sequential(nn.Linear(dim, num_classes), nn.Softplus())
        self.eog_head = nn.Sequential(nn.Linear(dim, num_classes), nn.Softplus())
        self.emg_head = nn.Sequential(nn.Linear(dim, num_classes), nn.Softplus())
        self.dropout = nn.Dropout(p = dropout_rate)
        
    def forward(self, X1, X2, X3, mask=None):
        # Check input sequence shape
        assert X1.shape == X2.shape == X3.shape, "Input sequences must have the same shape"

        if mask is None:
            mask = [True, True, True]

        x1 = self.dropout(self.eeg_embed(X1))
        x2 = self.dropout(self.eog_embed(X2))
        x3 = self.dropout(self.emg_embed(X3))
        
        if not mask[0]: x1 = torch.zeros_like(x1)
        if not mask[1]: x2 = torch.zeros_like(x2)
        if not mask[2]: x3 = torch.zeros_like(x3)

        pe1 = posemb_sincos_1d(x1)
        pe2 = posemb_sincos_1d(x2)
        pe3 = posemb_sincos_1d(x3)

        x1 = rearrange(x1, 'b ... d -> b (...) d') + pe1 + self.modal_embed[0]
        x2 = rearrange(x2, 'b ... d -> b (...) d') + pe2 + self.modal_embed[1]
        x3 = rearrange(x3, 'b ... d -> b (...) d') + pe3 + self.modal_embed[2]
        
        x1, x2, x3 = self.MultiStreamTransformer(x1, x2, x3, mask=mask)

        e1 = self.eeg_head(x1.mean(dim=1))
        e2 = self.eog_head(x2.mean(dim=1))
        e3 = self.emg_head(x3.mean(dim=1))

        if not mask[0]: e1 = torch.zeros_like(e1)
        if not mask[1]: e2 = torch.zeros_like(e2)
        if not mask[2]: e3 = torch.zeros_like(e3)

        
        return e1, e2, e3

    

if __name__ == "__main__":
    # --- 1. Parameter Settings ---
    batch_size = 4
    n_classes = 2
    seq_len = 1000
    patch_size = 20
    
    # --- 2. Simulated Data ---
    # Simulate three views' input (Batch, Channel, Seq)
    x1 = torch.randn(batch_size, 1, seq_len)
    x2 = torch.randn(batch_size, 1, seq_len)
    x3 = torch.randn(batch_size, 1, seq_len)
    X_list = [x1, x2, x3]
    
    # Simulate labels (Batch,)
    y = torch.randint(0, n_classes, (batch_size,))
    
    # --- 3. Instantiate the complete UDD model ---
    # Note: The parameters here should correspond to the UDD class's __init__
    udd_model = UDD(
        classes=n_classes, 
        dim=256, 
        depth=6, 
        heads=8, 
        seq_len=seq_len,
        patch_size=patch_size,
        attention_dropout=0.1,
        dropout_rate=0.1
    ).cuda() # Assuming you run on GPU, if no GPU, remove all .cuda() in the code

    # Move data to GPU
    X_list = [x.cuda() for x in X_list]
    y = y.cuda()

    # --- 4. Run forward propagation ---
    # global_step and lambda_epochs are used to control EDL annealing coefficient
    evidence_dict, evidence_a, loss, u_a = udd_model(X_list, y, global_step=10)
    # --- 5. Print result verification ---
    print("="*30)
    print("Model output check:")
    print(f"1. Number of evidence per view: {len(evidence_dict)}")
    for v_idx, e in evidence_dict.items():
        print(f"   - View {v_idx} evidence shape: {e.shape}") # Expected [4, 5]
        
    print(f"2. Total evidence shape after DS fusion: {evidence_a.shape}") # Expected [4, 5]
    print(f"3. Scalar loss: {loss.item():.4f}")
    print(f"4. Uncertainty u_a (average): {u_a.mean().item():.4f}")
    print("="*30)

    # Simple logical assertion test
    assert evidence_a.shape == (batch_size, n_classes), "Output dimension error!"
    assert not torch.isnan(loss), "NaN loss occurred!"
    print("Test passed! Model logic closed loop normal.")