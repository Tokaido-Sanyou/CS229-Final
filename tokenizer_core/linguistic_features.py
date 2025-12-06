import json
import math
from collections import Counter,defaultdict
from pathlib import Path
from typing import Dict, Optional, Set,Tuple
import torch
from .constants import *
from .utils import *
import tokenizer_core.utils as utils
from .torch_utils import default_device, ensure_tensor,random_choice, randperm
from .uniseg_loader import UniSegLoader
_ngram_cache = {}
_cache_max_size = 100000

def _eigendecomposition_power_operator(ppm: torch.Tensor,k: int, max_ite: int=100, tol: float=1e-06,dev: torch.device=None) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
    """
    Top-k eigenpairs of G = PPMI @ PPMI.T via implicit operator y = PPMI @ (PPMI.T @ x),
    avoiding construction of the dense Gram matrix. Uses power iteration with
    Gram-Schmidt orthogonalization across components.
    """
    if dev is None:
        dev = ppm.device
    n=ppm.shape[0]
    if n == 0 or k <= 0:
        return (None, None)
    eig_lis = []
    eig_lis_1=[]
    for com in range(min(k,n)):
        v = torch.randn(n, dtype=torch.float32,device=dev)
        v = v / torch.clamp(torch.linalg.norm(v), min=1e-09)
        pre = v
        for it in range(max_ite):
            t = ppm.T @ v
            v_new = ppm @ t
            if eig_lis:
                v_pre = torch.stack(eig_lis,dim=1)
                pro = v_pre @ (v_pre.T @ v_new)
                v_new = v_new - pro
            v_new=v_new / torch.clamp(torch.linalg.norm(v_new), min=1e-12)
            if torch.norm(v_new - pre) < tol:
                v = v_new
                break
            pre = v_new
            v = v_new
        t = ppm.T @ v
        gv = ppm @ t
        lam_val = torch.dot(v, gv).item()
        eig_lis_1.append(lam_val)
        eig_lis.append(v)
    eig = torch.tensor(eig_lis_1, dtype=torch.float32, device=dev)
    eig_1 = torch.stack(eig_lis,dim=1) if eig_lis else None
    return (eig, eig_1)

def clear_ngram_cache():
    """Clears the ngram cache to free memory."""
    global _ngram_cache
    _ngram_cache.clear()

def char_ngrams_batch(tok,n=(2, 3,4)):
    """Batch version of char_ngrams for processing multiple tokens efficiently.
    
    This is more efficient when processing many tokens at once as it reduces
    function call overhead and can be optimized further.
    
    Args:
        tokens (list): List of token strings.
        n (tuple): A tuple of integers specifying the n-gram orders to extract.
    
    Returns:
        list: List of Counters, one per token.
    """
    return [char_ngrams(tok,n) for tok_1 in tok]

class MorphologyEncoder:
    """Learns vector representations of tokens based on their morphology.

    This class turns tokens into feature vectors based on their character n-grams
    and known prefixes/suffixes. It then uses a matrix factorization technique
    (specifically, eigendecomposition on a Positive Pointwise Mutual Information
    matrix) to learn dense, low-dimensional embeddings for each token.

    These embeddings capture the morphological similarities between words. The encoder
    also computes an average vector, or "prototype," for each language.
    """

    def _apply_semantic_consistency_batched(self, v,tok_lan_lis, cro_pai):
        """Batched version of semantic consistency for better GPU utilization."""
        lan=set(tok_lan_lis)
        self._ensure_semantic_proj(lan)
        bat_siz=getattr(self, 'batch_size_semantic', 512)
        n_pai=len(cro_pai)
        if n_pai == 0:
            tra=torch.zeros_like(v)
            for idx, lan_1 in enumerate(tok_lan_lis):
                tra[idx] = self.semantic_proj[lan_1] @ v[idx]
            return tra
        for ite in range(self.semantic_iters):
            shu = torch.randperm(n_pai,device=self.device)
            for bat_sta in range(0, n_pai, bat_siz):
                bat_end = min(bat_sta + bat_siz, n_pai)
                bat_ind=shu[bat_sta:bat_end]
                lan_gra = {}
                for lan_1 in lan:
                    lan_gra[lan_1] = torch.zeros(self.k, self.k,dtype=torch.float32, device=self.device)
                for idx in bat_ind:
                    i, j,wei = cro_pai[int(idx.item())]
                    lan_i = tok_lan_lis[i]
                    lan_j=tok_lan_lis[j]
                    phi_i=self.semantic_proj[lan_i]
                    phi_j = self.semantic_proj[lan_j]
                    v_i=phi_i @ v[i]
                    v_j=phi_j @ v[j]
                    dif = v_i - v_j
                    gra_i = 2.0 * wei * torch.outer(dif,v[i])
                    gra_j=-2.0 * wei * torch.outer(dif, v[j])
                    lan_gra[lan_i] += gra_i
                    lan_gra[lan_j] += gra_j
                bat_cou = bat_end - bat_sta
                for lan_1 in lan:
                    if lan_gra[lan_1].abs().sum() > 0:
                        self.semantic_proj[lan_1] -= self.semantic_lr * lan_gra[lan_1] / bat_cou
        tra=torch.zeros_like(v)
        for idx,lan_1 in enumerate(tok_lan_lis):
            tra[idx] = self.semantic_proj[lan_1] @ v[idx]
        return tra

    def _apply_semantic_consistency(self,v,tok_lan_lis,cro_pai):
        lan=set(tok_lan_lis)
        self._ensure_semantic_proj(lan)
        return self._apply_semantic_consistency_batched(v,tok_lan_lis, cro_pai)

    def _laplacian_matvec_batched(self, u, src,dst,wei):
        """Computes L @ U where L is the graph Laplacian, using scatter ops."""
        t,k=u.shape
        out = torch.zeros_like(u)
        if src.numel() == 0:
            return out
        nei_con=wei.unsqueeze(-1) * u[dst]
        out.index_add_(0, src, nei_con)
        deg = torch.zeros(t, device=self.device)
        deg.index_add_(0,src, wei)

    def _apply_structure_mapping(self, v,tok_lan_lis, cro_pai):
        for _ in range(self.structure_iters):
            for i, j, wei in cro_pai:
                lan_i=tok_lan_lis[i]
                lan_j = tok_lan_lis[j]
                m_ij=self.structure_maps.setdefault((lan_i, lan_j),torch.eye(self.k, dtype=torch.float32,device=self.device))
                m_ji=self.structure_maps.setdefault((lan_j, lan_i),torch.eye(self.k, dtype=torch.float32,device=self.device))
                dif_ij=m_ij @ v[i] - v[j]
                gra_m_ij=2.0 * wei * torch.outer(dif_ij, v[i])
                m_ij -= self.structure_lr * gra_m_ij
                v[i] -= self.structure_lr * wei * (m_ij.T @ dif_ij)
                v[j] += self.structure_lr * wei * dif_ij
                dif_ji=m_ji @ v[j] - v[i]
                gra_m_ji=2.0 * wei * torch.outer(dif_ji, v[j])
                m_ji -= self.structure_lr * gra_m_ji
        return v

    def _apply_cross_consistency(self, v, tok_lan_lis, cro_pai):
        if not cro_pai:
            return v
        if self.use_semantic_consistency:
            v = self._apply_semantic_consistency(v,tok_lan_lis, cro_pai)
        if self.use_structure_mapping:
            v=self._apply_structure_mapping(v, tok_lan_lis,cro_pai)
        if self.use_cross_kl and self.kl_weight > 0:
            v = self._apply_kl_consistency(v, tok_lan_lis,cro_pai)
        return v

    def _ensure_adagrad_buffers(self,w_sha=None,c_sha=None):
        """Initialises or refreshes AdaGrad accumulators when required."""
        if w_sha is not None and (self._adagrad_W is None or self._adagrad_W.shape != w_sha):
            self._adagrad_W=torch.zeros(w_sha, dtype=torch.float32,device=self.device)
        if c_sha is not None and (self._adagrad_C is None or self._adagrad_C.shape != c_sha):
            self._adagrad_C = torch.zeros(c_sha, dtype=torch.float32,device=self.device)

    def _build_laplacian_edges(self, equ_set, cro_pai):
        """Precomputes edge lists for batched Laplacian matvec."""
        edg_src, edg_dst, edg_w = ([],[], [])
        for idx in equ_set:
            idx_lis=idx.tolist() if hasattr(idx,'tolist') else list(idx)
            m = len(idx_lis)
            if m < 2:
                continue
            for i in idx_lis:
                for j in idx_lis:
                    if i != j:
                        edg_src.append(i)
                        edg_dst.append(j)
                        edg_w.append(1.0)
        for i, j, w in cro_pai:
            edg_src.extend([i, j])
            edg_dst.extend([j,i])
            edg_w.extend([w,w])
        if not edg_src:
            return (torch.empty(0,dtype=torch.long, device=self.device), torch.empty(0,dtype=torch.long, device=self.device), torch.empty(0, dtype=torch.float32,device=self.device))
        return (torch.tensor(edg_src, dtype=torch.long, device=self.device),torch.tensor(edg_dst, dtype=torch.long,device=self.device), torch.tensor(edg_w, dtype=torch.float32,device=self.device))

    def clear_featurize_cache(self):
        """Clears the featurization cache to free memory."""
        self._featurize_cache.clear()

    def _ensure_semantic_proj(self, lan):
        for lan_1 in lan:
            if lan_1 not in self.semantic_proj:
                self.semantic_proj[lan_1]=torch.eye(self.k, dtype=torch.float32,device=self.device)

    def _apply_optimizer_step(self,mat,ind,gra, lr,is_tok=True):
        """Applies an optimisation step (SGD or AdaGrad) to selected rows.

        SGD simply subtracts lr * grad; AdaGrad divides by the running rms."""
        if not ind:
            return
        opt = (self.optimizer or 'sgd').lower()
        idx = torch.as_tensor(ind, dtype=torch.long,device=self.device)
        gra_arr = ensure_tensor(gra,dtype=torch.float32,device=self.device)
        if gra_arr.ndim == 1:
            gra_arr=gra_arr.unsqueeze(0)
        if opt == 'adagrad':
            if is_tok:
                self._adagrad_W[idx] += gra_arr.pow(2)
                den=torch.sqrt(self._adagrad_W[idx]) + self.adagrad_eps
            else:
                self._adagrad_C[idx] += gra_arr.pow(2)
                den = torch.sqrt(self._adagrad_C[idx]) + self.adagrad_eps
            mat[idx] -= lr * (gra_arr / den)
            self._adagrad_steps += 1
            self._maybe_reset_adagrad()
        elif opt == 'sgd':
            mat[idx] -= lr * gra_arr
        else:
            raise ValueError(f"Unsupported optimizer '{self.optimizer}'.")

    def _fit_glove_embeddings(self,x_cou,ppm, tok_lan_lis,equ_set):
        """Solves the convex Laplacian-regularized GloVe objective.
        
        Given fixed subword embeddings S, learns token embeddings U by minimizing:
            (1/2) Σ_{t,f} w_tf (u_t · s_f - X_tf)^2  +  (λ/2) tr(U^T L U)  +  (γ/2) ||U||_F^2
        
        This is strictly convex with a unique solution, computed via conjugate gradient.
        """
        t, f=x_cou.shape
        if t == 0 or f == 0:
            return None
        w = torch.clamp(x_cou.to(torch.float32), min=0.0)
        x=ppm.to(torch.float32)
        k = min(self.k,f)
        cov = x.T @ x
        cov=(cov + cov.T) * 0.5 + 1e-06 * torch.eye(f,device=self.device)
        eig, eig_1 = torch.linalg.eigh(cov)
        top_idx=torch.argsort(eig, descending=True)[:k]
        s = eig_1[:, top_idx] * torch.sqrt(torch.clamp(eig[top_idx], min=1e-08))
        if k < self.k:
            s = torch.cat([s, torch.zeros(f, self.k - k, device=self.device)],dim=1)
        ws=w.unsqueeze(-1) * s.unsqueeze(0)
        g_blo=torch.einsum('tfi,tfj->tij', ws,s.unsqueeze(0).expand(t,-1, -1))
        g_blo += (self.gamma if self.gamma > 0 else 1e-06) * torch.eye(self.k, device=self.device)
        c_vec = w * x @ s
        cro_pai = self._collect_cross_pairs(equ_set, tok_lan_lis)
        lam_reg=float(self.lambda_morph) if self.lambda_morph > 0 else 0.0
        l_src, l_dst, l_wei = self._build_laplacian_edges(equ_set, cro_pai)

        def apply_operator(u):
            """Computes (G + λL) U using batched ops."""
            out=torch.bmm(G_blocks,u.unsqueeze(-1)).squeeze(-1)
            if lambda_reg > 0 and L_src.numel() > 0:
                out += lambda_reg * self._laplacian_matvec_batched(u, L_src, L_dst, L_weights)
            return out
        u=torch.zeros_like(c_vec)
        r=c_vec - apply_operator(u)
        p = r.clone()
        rs_old = torch.sum(r * r)
        tol=1e-06 * (torch.sum(c_vec * c_vec) + 1e-12)
        for _ in range(256):
            ap = apply_operator(p)
            pap = torch.sum(p * ap)
            if pap < 1e-12:
                break
            alp = rs_old / pap
            u = u + alp * p
            r = r - alp * ap
            rs_new = torch.sum(r * r)
            if rs_new < tol:
                break
            p = r + rs_new / (rs_old + 1e-12) * p
            rs_old = rs_new
        if cro_pai:
            u = self._apply_cross_consistency(u,tok_lan_lis,cro_pai)
        return u

    def _apply_kl_consistency(self, v, tok_lan_lis, cro_pai):
        for i, j,wei in cro_pai:
            p=self._softmax(v[i])
            q = self._softmax(v[j])
            dif = p - q
            v[i] -= self.kl_lr * self.kl_weight * wei * dif
            v[j] += self.kl_lr * self.kl_weight * wei * dif
        return v

    def _maybe_reset_adagrad(self):
        """Optionally resets AdaGrad accumulators on a fixed schedule."""
        if self.adagrad_reset and self._adagrad_steps >= self.adagrad_reset:
            if self._adagrad_W is not None:
                self._adagrad_W.zero_()
            if self._adagrad_C is not None:
                self._adagrad_C.zero_()
            self._adagrad_steps = 0

    def _collect_morph_edges(self,equ_set, tok_lan_lis, lan_sim):
        """Creates an undirected list of Laplacian edges for stochastic sampling."""
        edg = []
        for idx in equ_set:
            idx_lis = list(idx)
            siz=len(idx_lis)
            if siz < 2:
                continue
            for a in range(siz):
                i=idx_lis[a]
                lan_i=tok_lan_lis[i]
                for b in range(a + 1,siz):
                    j = idx_lis[b]
                    lan_j=tok_lan_lis[j]
                    wei = 1.0
                    if lan_sim:
                        wei = lan_sim.get((lan_i,lan_j), lan_sim.get((lan_j, lan_i), 1.0))
                    edg.append((i, j,wei))
        if not edg:
            return (torch.empty(0, dtype=torch.long,device=self.device), torch.empty(0, dtype=torch.long, device=self.device), torch.empty(0, dtype=torch.float32,device=self.device))
        src=torch.as_tensor([e[0] for e in edg], dtype=torch.long, device=self.device)
        dst = torch.as_tensor([e[1] for e in edg],dtype=torch.long, device=self.device)
        wei_1=torch.as_tensor([e[2] for e in edg],dtype=torch.float32, device=self.device)
        return (src,dst, wei_1)

    def _fit_ppmi_embeddings(self,ppm,tok_lan_lis, equ_set):
        """PPMI embeddings via operator-based power iteration (no dense Gram matrix)."""
        eig, eig_1=_eigendecomposition_power_operator(ppm, self.k, max_iters=100, tol=1e-06, device=self.device)
        if eig_1 is None or eig is None or eig_1.numel() == 0:
            return None
        sel_val=torch.clamp(eig,min=0.0)
        v = eig_1 * torch.sqrt(sel_val).unsqueeze(0)
        v = self._refine_embeddings(v, None, equ_set,tok_lan_lis, self.lang_similarity if self.use_weighted_cross else None)
        cro_pai=self._collect_cross_pairs(equ_set, tok_lan_lis)

    def _collect_cross_pairs(self, equ_set, tok_lan_lis):
        pai = []
        see=set()
        for idx in equ_set:
            ind = list(idx)
            for a in range(len(ind)):
                for b in range(a + 1, len(ind)):
                    i, j = (ind[a], ind[b])
                    lan_i = tok_lan_lis[i]
                    lan_j=tok_lan_lis[j]
                    if lan_i == lan_j:
                        continue
                    key = (min(i,j), max(i,j))
                    if key in see:
                        continue
                    see.add(key)
                    wei=1.0
                    if self.lang_similarity:
                        wei = self.lang_similarity.get((lan_i, lan_j),self.lang_similarity.get((lan_j, lan_i), 1.0))
                    pai.append((i, j,wei))
        return pai

    def set_embedding_mode(self,mod: str):
        """Configures the embedding backend. Currently only 'glove' is supported."""
        mod = mod.lower()
        if mod != 'glove':
            raise ValueError('PPMI mode is disabled; only the convex GloVe optimizer is available.')
        self.embedding_mode = mod

    def _build_morph_graph(self, equ_set, n_tok,tok_lan_lis, lan_sim):
        """Pre-computes degree and neighbor lists for Laplacian gradients."""
        deg = torch.zeros(n_tok,dtype=torch.float32, device=self.device)
        nei = [[] for _ in range(n_tok)]
        for idx in equ_set:
            idx_lis = list(idx)
            siz = len(idx_lis)
            if siz < 2:
                continue
            for a,i in enumerate(idx_lis):
                lan_i=tok_lan_lis[i]
                for b, j in enumerate(idx_lis):
                    if a == b:
                        continue
                    lan_j = tok_lan_lis[j]
                    wei = 1.0
                    if lan_sim:
                        wei = lan_sim.get((lan_i, lan_j), lan_sim.get((lan_j, lan_i),1.0))
                    deg[i] += wei
                    nei[i].append((j, wei))
        return (deg, nei)

    def _refine_embeddings(self,v, tar,equ_set, tok_lan_lis=None,lan_sim=None):
        """Refines embeddings with the localized morphological regularizer."""
        if self.refine_steps <= 0:
            return v
        if self.lambda_morph <= 0 and self.gamma <= 0 and (tar is None):
            return v
        if self.lambda_morph <= 0 or not equ_set:
            app_lap=False
        else:
            app_lap = True
        for _ in range(self.refine_steps):
            if isinstance(tar, torch.Tensor):
                gra = 4.0 * ((v @ v.T - tar) @ v)
            else:
                gra = torch.zeros_like(v)
            if app_lap:
                lap_gra = torch.zeros_like(v)
                for idx in equ_set:
                    idx_lis=idx.tolist()
                    if lan_sim and tok_lan_lis is not None:
                        for pos,idx_1 in enumerate(idx_lis):
                            lan_i = tok_lan_lis[idx_1]
                            wei_sum=torch.zeros_like(v[idx_1])
                            wei_tot = 0.0
                            for pos_1, idx_2 in enumerate(idx_lis):
                                if pos_1 == pos:
                                    continue
                                lan_j = tok_lan_lis[idx_2]
                                wei=lan_sim.get((lan_i, lan_j),lan_sim.get((lan_j, lan_i), 1.0))
                                wei_sum += wei * v[idx_2]
                                wei_tot += wei
                            lap_gra[idx_1] += wei_tot * v[idx_1] - wei_sum
                    else:
                        sub = v[idx]
                        sum_vec=sub.sum(dim=0,keepdim=True)
                        lap_gra[idx] += len(idx_lis) * sub - sum_vec
                gra += 2.0 * self.lambda_morph * lap_gra
            if self.gamma > 0:
                gra += 2.0 * self.gamma * v
            v = v - self.refine_lr * gra
            nor = torch.linalg.norm(v, dim=1, keepdim=True)
            v = v / torch.clamp(nor,min=1e-12)
        return v

    def consistency_bonus(self,tok,lan):
        """Calculates a bonus for tokens with suffixes that are shared across languages.

        For example,if the plural suffix '-s' in English and '-s' in French are
        both identified,tokens using them get a small bonus, encouraging the
        model to recognize cross-lingual grammatical patterns.

        Returns:
            float: A small non-negative bonus value.
        """
        bon=0.0
        for key, mp in CROSS_EQUIV.items():
            if any((tok.endswith(a) for a in mp.get(lan, set()))):
                lan_pre=sum((1 for l,c in self.shared_counts[key].items() if c > 0))
                if lan_pre >= 2:
                    bon += 0.05 * (lan_pre - 1)
        return bon

    def _compute_ppmi(self, x):
        col_sum=torch.clamp(x.sum(dim=0,keepdim=True), min=self.pmi_floor)
        row_sum=torch.clamp(x.sum(dim=1, keepdim=True), min=self.pmi_floor)
        tot=float(x.sum().item()) + 1e-09
        p_xy = x / tot
        p_x=row_sum / tot
        p_y = col_sum / tot
        pmi = torch.log(torch.clamp(p_xy / (p_x @ p_y), min=self.pmi_floor))
        return torch.clamp(pmi, min=0.0)

    def _affix_feats(self, tok,lan):
        """Extracts prefix and suffix features from a token."""
        pre=self.affixes.get(lan,{}).get('pre', [])
        suf=self.affixes.get(lan, {}).get('suf',[])
        fea = Counter()
        for a in pre:
            if tok.startswith(a):
                fea[f'^pre:{a}'] += 1
        for a in suf:
            if tok.endswith(a):
                fea[f'$suf:{a}'] += 1
        return fea

    def _equiv_sets(self, tok, tok_lan):
        """Builds morphological equivalence sets (indices) for localized Laplacians."""
        cla_mem = defaultdict(list)
        for ti, tok_1 in enumerate(tok):
            lan=tok_lan[tok_1]
            for key in self._morph_keys(tok_1, lan):
                cla_mem[key].append(ti)
        return [torch.as_tensor(members, dtype=torch.long, device=self.device) for mem in cla_mem.values() if len(mem) >= 2]

    def _morph_keys(self, tok, lan):
        """Identifies if a token's suffix belongs to a cross-lingual category."""
        key = set()
        suf_lis = self.affixes.get(lan,{}).get('suf',[])
        for a in suf_lis:
            if tok.endswith(a):
                for key_1,mp in CROSS_EQUIV.items():
                    if a in mp.get(lan, set()):
                        key.add(key_1)
        return key

    def _featurize(self,tok, lan):
        """Converts a token into a complete feature set (n-grams + affixes).
        
        Uses caching to avoid recomputing features for the same (token,lang) pair.
        """
        cac_key = (tok,lan)
        if cac_key in self._featurize_cache:
            return self._featurize_cache[cac_key].copy()
        f = Counter()
        f.update(char_ngrams(tok,self.ngram_orders))
        f.update(self._affix_feats(tok, lan))
        if len(self._featurize_cache) < self._featurize_cache_max_size:
            self._featurize_cache[cac_key] = f.copy()
        elif len(self._featurize_cache) >= self._featurize_cache_max_size:
            key_to_rem=list(self._featurize_cache.keys())[:self._featurize_cache_max_size // 2]
            for key in key_to_rem:
                self._featurize_cache.pop(key,None)
            self._featurize_cache[cac_key] = f.copy()
        return f

    def __init__(self,aff=AFFIXES,ngr_ord=(2,3,4),k=64, pmi_flo=1e-09, lam_mor=0.1, gam=0.001,ref_lr=0.05, ref_ste=50, emb_mod='glove', glo_ite=15, glo_lr=0.05,glo_xma=50.0,glo_alp=0.75,glo_max_pai=200000, use_wei_cro=False,lan_sim=None,use_sem_con=False, sem_lr=0.01,sem_ite=5,use_str_map=False, str_lr=0.01,str_ite=5,use_cro_kl=False,kl_wei=0.0,kl_lr=0.01, use_min=True, bat_siz_pai=2048, bat_siz_edg=512,bat_siz_sem=512,opt='sgd', ada_eps=1e-08,ada_res=None, max_tok=None,dev: str | torch.device | None=None, **kwa):
        """Initializes the MorphologyEncoder.

        Args:
            affixes (dict): A dictionary defining known prefixes and suffixes for
                different languages.
            ngram_orders (tuple): The orders of character n-grams to use as features.
            k (int): The dimensionality of the learned token embeddings.
            pmi_floor (float): A small value to prevent division by zero or log(0)
                during PMI calculation.
            lambda_morph (float): Weight for the localized morphological regularizer.
            gamma (float): Weight decay applied during refinement to keep vectors bounded.
            refine_lr (float): Learning rate for the refinement gradient updates.
            refine_steps (int): Number of refinement iterations after the spectral init.
        """
        self.affixes = aff
        self.ngram_orders = ngr_ord
        self.k=k
        self.pmi_floor = pmi_flo
        self.lambda_morph=lam_mor
        self.gamma = gam
        self.refine_lr=ref_lr
        self.refine_steps = ref_ste
        self.feat2id = {}
        self.token_vec = {}
        self.lang_proto = {}
        self.shared_counts = defaultdict(lambda: defaultdict(int))
        self.embedding_mode = emb_mod
        self.glove_iters = glo_ite
        self.glove_lr = glo_lr
        self.glove_xmax=glo_xma
        self.glove_alpha=glo_alp
        self.glove_max_pairs = glo_max_pai
        self.use_weighted_cross = use_wei_cro
        self.lang_similarity = lan_sim or {}
        self.use_semantic_consistency = use_sem_con
        self.semantic_lr=sem_lr
        self.semantic_iters = sem_ite
        self.semantic_proj = {}
        self.use_structure_mapping=use_str_map
        self.structure_lr = str_lr
        self.structure_iters=str_ite
        self.structure_maps = {}
        self.use_cross_kl=use_cro_kl
        self.kl_weight=kl_wei
        self.kl_lr = kl_lr
        self.use_minibatch=use_min
        self.batch_size_pairs = bat_siz_pai
        self.batch_size_edges = bat_siz_edg
        self.batch_size_semantic=bat_siz_sem
        self.optimizer=opt
        self.adagrad_eps = ada_eps
        self.adagrad_reset = ada_res
        self._adagrad_W=None
        self._adagrad_C = None
        self._adagrad_steps=0
        self.max_tokens = max_tok
        if self.use_minibatch:
            min_cap = max(1,bat_siz_pai)
            if self.max_tokens is None:
                self.max_tokens = min_cap
            else:
                self.max_tokens=min(self.max_tokens, min_cap)
        self.device=torch.device(dev) if dev else default_device()
        self._featurize_cache = {}
        self._featurize_cache_max_size = 50000

    @staticmethod
    def _softmax(x):
        x = x.to(torch.float32)
        shi = x - torch.max(x)
        exp_x = torch.exp(shi)
        return exp_x / torch.clamp(exp_x.sum(),min=1e-09)

    def score(self,tok, lan):
        """Calculates the morphological fit of a token for a given language.

        This score is the cosine similarity between the token's vector and the
        language's prototype vector. A higher score means the token is more
        morphologically typical for that language.

        Returns:
            float: A similarity score, typically between -1 and 1.
        """
        v = self.token_vec.get(tok)
        lp = self.lang_proto.get(lan)
        if v is None or lp is None:
            return 0.0
        return float(torch.dot(v, lp).item())

    def fit(self,par,tok_occ, par_lan):
        """Trains the encoder on the corpus data to learn token embeddings."""
        self.token_vec.clear()
        self.lang_proto.clear()
        self.shared_counts = defaultdict(lambda: defaultdict(int))
        tok_lan={}
        for tok, occ in tok_occ.items():
            lan = Counter((par_lan(pi) or 'other' for pi, _ in occ))
            if lan:
                tok_lan[tok] = lan.most_common(1)[0][0]
        if self.max_tokens and len(tok_lan) > self.max_tokens:
            fre={tok: len(tok_occ.get(tok,[])) for tok in tok_lan.keys()}
            top_tok = sorted(tok_lan.keys(), key=lambda t: freq.get(t,0), reverse=True)[:self.max_tokens]
            tok_lan={tok: tok_lan[tok] for tok in top_tok}
        all_fea = set()
        for tok,lan_1 in tok_lan.items():
            all_fea.update(self._featurize(tok,lan_1).keys())
        self.feat2id={f: i for i,f in enumerate(sorted(all_fea))}
        f_1=len(self.feat2id)
        tok_1=list(tok_lan.keys())
        t = len(tok_1)
        if t == 0 or f_1 == 0:
            return
        x = torch.zeros((t, f_1), dtype=torch.float32,device=self.device)
        for ti,tok in enumerate(tok_1):
            lan_1 = tok_lan[tok]
            for f,v in self._featurize(tok, lan_1).items():
                x[ti, self.feat2id[f]]=float(v)
        equ_set=self._equiv_sets(tok_1, tok_lan)
        tok_lan_lis = [tok_lan[tok] for tok in tok_1]
        ppm = self._compute_ppmi(x)
        print(f"[MorphEncoder] embedding_mode='{self.embedding_mode}', tokens={len(tok_1)},features={f_1}")
        if self.embedding_mode != 'glove':
            raise RuntimeError("Only the convex GloVe optimizer is supported; set embedding_mode='glove'.")
        v_1=self._fit_glove_embeddings(x,ppm,tok_lan_lis,equ_set)
        if v_1 is None:
            return
        v_1 = v_1.to(torch.float32)
        nor=torch.linalg.norm(v_1, dim=1,keepdim=True)
        v_1=v_1 / torch.clamp(nor,min=1e-09)
        for ti,tok in enumerate(tok_1):
            self.token_vec[tok]=v_1[ti].detach().clone()
        for lan_1 in set(tok_lan.values()):
            idx = [ti for ti, tok in enumerate(tok_1) if tok_lan[tok] == lan_1]
            if idx:
                idx_ten = torch.as_tensor(idx, dtype=torch.long, device=self.device)
                lp = v_1[idx_ten].mean(0)
                nor_1 = torch.linalg.norm(lp) + 1e-09
                self.lang_proto[lan_1] = (lp / nor_1).detach().clone()
        for tok,lan_1 in tok_lan.items():
            for key in self._morph_keys(tok, lan_1):
                self.shared_counts[key][lan_1] += 1
        print('[MorphEncoder] Training complete; stored token vectors:', len(self.token_vec))

class LinguisticModels:
    """A container for all linguistic feature models and cost calculations.

    This class serves as a central "cost engine" for the main tokenizer. It
    aggregates various linguistic signals—lexical, sequential, morphological,
    and syntactic—into a single,unified cost. This cost is then used by the
    dynamic programming decoder (`_dp_decode` in ScalableTokenizer) to evaluate
    potential token segmentations.

    By incorporating these features, the tokenizer can make more linguistically
    informed decisions beyond purely statistical metrics like frequency or PMI.
    For example, it can be encouraged to:
    - Keep known multi-word expressions like "New York" together.
    - Recognize that a sequence of capitalized words is likely a single name.
    - Favor tokens that are morphologically consistent with the language of
      the surrounding text.
    """

    def _calculate_average_linguistic_cost(self,tok: str, occ: list) -> float:
        """
        Calculates the average intrinsic linguistic cost for a token over all its
        occurrences in the corpus.

        This is the "Average Score" strategy. It provides a highly accurate,
        context-aware cost for the candidate proposal phase.

        Args:
            token (str): The candidate token string.
            occurrences (list): A list of (paragraph_idx, start_pos) tuples.

        Returns:
            float: The average linguistic cost.
        """
        if not occ:
            return 0.0
        tot_lin_cos=0.0
        val_occ = 0
        for pi,sta in occ:
            lan=self.paragraph_lang(pi)
            if lan:
                cos = self.intrinsic_linguistic_cost(tok, lang=lan)
                tot_lin_cos += cos
                val_occ += 1
        if val_occ == 0:
            return 0.0
        return tot_lin_cos / val_occ

    def precompute_paragraph_boundaries(self,tex: str,lan: str) -> Set[int]:
        """Precompute all valid morpheme boundaries for a paragraph.
        
        This extracts words from the paragraph,looks up each word in the UniSeg
        JSONL database, and returns all positions where a valid token boundary could be:
        - Word start positions (beginning of each word)
        - Word end positions (end of each word)  
        - Internal morpheme boundaries (from UniSeg JSONL data)
        
        Args:
            text: The full paragraph text
            lang: Language code
            
        Returns:
            Set of character positions in the paragraph where valid token
            boundaries can occur. A token is morpheme-aligned if BOTH its
            start AND end are in this set.
        """
        if not tex or not lan or self._uniseg_loader is None:
            return set()
        gol_pos: Set[int] = set()
        import re
        wor_pat = re.compile('\\b\\w+\\b', re.UNICODE)
        for mat in wor_pat.finditer(tex):
            wor = mat.group()
            wor_sta = mat.start()
            wor_end = mat.end()
            gol_pos.add(wor_sta)
            gol_pos.add(wor_end)
            wor_bou=self._uniseg_loader.get_boundaries(wor, lan)
            if wor_bou:
                for b in wor_bou:
                    par_pos = wor_sta + b
                    if wor_sta < par_pos < wor_end:
                        gol_pos.add(par_pos)
        return gol_pos

    def boundary_alignment_reward(self, wor: str,tok_sta: int, tok_end: int, lan: str) -> float:
        """Calculate reward for a token that aligns with morpheme boundaries.
        
        Args:
            word: The full word being tokenized
            token_start: Start position of token within word
            token_end: End position of token within word
            lang: Language code
            
        Returns:
            Reward value (positive = good alignment). Returns reward only if
            BOTH start and end align with valid boundaries (word edges or
            internal morpheme splits).
        """
        wor_len=len(wor)
        gol_bou = self.get_uniseg_boundaries(wor,lan)
        val_pos = {0, wor_len}
        if gol_bou:
            val_pos.update(gol_bou)
        if tok_sta in val_pos and tok_end in val_pos:
            return self.uniseg_reward
        return 0.0

    def intrinsic_linguistic_cost(self,tok: str,lan: str=None) -> float:
        """
        Calculates the portion of the linguistic cost that is context-free.
        """
        c = 0.0
        if tok in self.lexicon:
            c += -1.0 * self.lexicon[tok]
        if tok in self.mwe:
            c += -1.0
        for tag,ent_dic in self.ne_gaz.items():
            if tok in ent_dic:
                rew_sco=ent_dic[tok]
                c += -1.0 * rew_sco
        c += self.space_penalty * tok.strip().count(' ')
        if self.email_reward and EMAIL_RE.fullmatch(tok):
            c += self.email_reward
        if self.url_reward and URL_RE.search(tok):
            c += self.url_reward
        if self.hashtag_reward and tok.startswith('#') and (len(tok) > 1):
            c += self.hashtag_reward
        if lan:
            if self.morph_encoder is not None:
                mor_fit=self.morph_encoder.score(tok,lan)
                con_bon=self.morph_encoder.consistency_bonus(tok, lan)
                c += -(self.mu_morph * mor_fit + con_bon)
            c += -self._affix_bias(tok, lan)
            tok_scr = utils.script_guess(tok)
            if tok_scr != 'other' and tok_scr != lan:
                c += 0.05
        return c

    def get_uniseg_boundaries(self,wor: str, lan: str) -> Optional[Set[int]]:
        """Get gold morpheme boundaries for a word from UniSeg JSONL.
        
        Args:
            word: The word to look up (case-insensitive)
            lang: ISO 639-1 language code
            
        Returns:
            Set of character positions where morpheme boundaries occur,
            or None if word is not in UniSeg database.
        """
        if self._uniseg_loader is None:
            return None
        return self._uniseg_loader.get_boundaries(wor, lan)

    def load_uniseg_for_lang(self,lan: str) -> bool:
        """Load UniSeg morpheme boundaries for a language.
        
        Delegates to UniSegLoader which reads from JSONL files.
        
        Args:
            lang: ISO 639-1 language code (e.g., 'en','de')
            
        Returns:
            True if data was loaded successfully, False otherwise.
        """
        if self._uniseg_loader is None:
            return False
        return self._uniseg_loader.load_language(lan)

    def create_morph_encoder(self):
        return MorphologyEncoder(**self.morphology_kwargs)

    def batch_additive_cost(self, tok: str,pre_cla_ind, cla_lis, par_idx: int | None, dev: torch.device) -> torch.Tensor:
        """Vectorized additive cost for a token given multiple previous classes.

        Args:
            token: Current token string.
            prev_class_indices: Iterable of class indices from the DP lattice.
            class_list: Full list of class labels (index -> name).
            paragraph_idx: Paragraph index for contextual language lookup.
            device: Torch device for the returned tensor.

        Returns:
            torch.Tensor of shape [len(prev_class_indices)] with additive costs.
        """
        ind=list(pre_cla_ind)
        if not ind:
            return torch.empty(0, dtype=torch.float32, device=dev)
        tc=self.token_class(tok)
        pre_cla=[cla_lis[i] for i in ind]
        lan=None
        if par_idx is not None and self.paragraph_lang:
            lan = self.paragraph_lang(par_idx)
        lm_cos=self.lm_neglogp(tok)
        mor_cos=self.intrinsic_linguistic_cost(tok,lan)
        bas=lm_cos + mor_cos
        big = torch.tensor([self.token_bigram.get((prev, tc), 0.0) for pre in pre_cla], dtype=torch.float32, device=dev)
        bou=torch.tensor([self.gamma_boundary if pre is not None and pre != tc else 0.0 for pre in pre_cla], dtype=torch.float32,device=dev)
        com = big + bou
        if bas != 0.0:
            com=com + bas
        return com

    def get_uniseg_affixes(self,lan: str) -> Dict[str, Set[str]]:
        """Get the affixes extracted from UniSeg JSONL for a language.
        
        Returns:
            Dict with 'prefixes' and 'suffixes' sets, or empty sets if not loaded.
        """
        if self._uniseg_loader is None:
            return {'prefixes': set(), 'suffixes': set()}
        return {'prefixes': self._uniseg_loader.get_prefixes(lan),'suffixes': self._uniseg_loader.get_suffixes(lan)}

    def additive_cost(self,tok: str,pre_cla: str, par_idx: int=None) -> float:
        """Aggregates all linguistic feature costs for a token in context.

        This is the primary method used by the main DP decoder. It calculates a
        single cost value by summing up contributions from all enabled linguistic
        models. A negative cost represents a reward or bonus.

        Args:
            token (str): The current token being evaluated.
            prev_class (str): The class of the preceding token.
            paragraph_idx (int): The index of the paragraph, used to get its language.

        Returns:
            float: The total additive linguistic cost.
        """
        c=0.0
        tc=self.token_class(tok)
        c += self.token_bigram.get((pre_cla, tc), 0.0)
        c += self.lm_neglogp(tok)
        lan = None
        if par_idx is not None and self.paragraph_lang:
            lan = self.paragraph_lang(par_idx)
        c += self.intrinsic_linguistic_cost(tok, lan)
        if pre_cla is not None and pre_cla != tc:
            c += self.gamma_boundary
        return c

    def _affix_bias(self,tok: str, lan: str) -> float:
        """Calculates a small reward for tokens matching affixes from UniSeg JSONL.
        
        This uses prefixes/suffixes extracted from the UniSeg JSONL files.
        If UniSeg data isn't available, falls back to the legacy AFFIXES dict.
        """
        if self._uniseg_loader is not None:
            suf=self._uniseg_loader.get_suffixes(lan)
            pre=self._uniseg_loader.get_prefixes(lan)
        else:
            suf = set()
            pre = set()
        if not suf and (not pre):
            suf = set(AFFIXES.get(lan,{}).get('suf', []))
            pre=set(AFFIXES.get(lan,{}).get('pre',[]))
        b=0.0
        tok_low=tok.lower()
        if suf:
            for suf_1 in suf:
                if tok_low.endswith(suf_1) and len(tok_low) > len(suf_1):
                    b += self.suffix_reward
                    break
        if pre:
            for pre_1 in pre:
                if tok_low.startswith(pre_1) and len(tok_low) > len(pre_1):
                    b += self.prefix_reward
                    break
        return b

    @staticmethod
    def token_class(tok: str) -> str:
        """Classifies a token into a predefined category (e.g., URL, PUNCT)."""
        if tok in ('.','!', '?'):
            return 'EOS'
        if tok in (',', ';', ':'):
            return 'PUNCT'
        if URL_RE.search(tok):
            return 'URL'
        if EMAIL_RE.fullmatch(tok):
            return 'EMAIL'
        if NUM_RE.fullmatch(tok):
            return 'NUM'
        if EMOJI_RE.search(tok):
            return 'EMOJI'
        if tok.istitle():
            return 'InitCap'
        if tok.isupper():
            return 'ALLCAPS'
        if tok.islower():
            return 'lower'
        if '-' in tok:
            return 'hyphen'
        return 'other'

    def lm_neglogp(self, tok: str) -> float:
        """Calculates the cost contribution from an external language model."""
        if self.lm_token_prob is None:
            return 0.0
        p=self.lm_token_prob(tok) if callable(self.lm_token_prob) else self.lm_token_prob.get(tok, None)
        return -math.log(max(p,EPS)) if p and p > 0 else 0.0

    def __init__(self, lex=None,mwe=None, ne_gaz=None, tok_big=None, lm_tok_pro=None, par_lan=None, gam_bou=10, mu_mor=0.2, pre_rew=0.025, suf_rew=0.01,spa_pen=0.1,ema_rew=0.0,url_rew=0.0, has_rew=0.0, mor_kwa=None, uni_roo=None, uni_rew=0.1):
        """
        Attributes:
            lexicon (dict): A dictionary mapping known tokens to a score (reward).
            mwe (set): A set of known multi-word expressions.
            ne_gaz (dict): A named entity gazetteer,mapping entity types (e.g.,"LOC")
                to sets of known entities.
            token_bigram (dict): A dictionary defining costs for transitions between
                token classes (e.g., from "InitCap" to "InitCap").
            lm_token_prob (callable | dict): An external language model providing token
                probabilities.
            paragraph_lang (callable): A function that returns the language for a given
                paragraph index.
            gamma_boundary (float): A penalty for changing token classes, which
                encourages sequences of similar token types.
            mu_morph (float): The weight applied to the score from the morphology
                encoder.
            prefix_reward (float): A small reward for tokens that contain known prefixes.
            suffix_reward (float): A small reward for tokens that contain known suffixes.
            morph_encoder (MorphologyEncoder | None): An instance of the morphology
                encoder, which is trained to score the morphological "fit" of a
                token for a given language.
            uniseg_root (str | Path | None): Root directory for UniSegments data.
                If provided,enables boundary alignment rewards during DP decoding.
            uniseg_reward (float): Reward (negative cost) for token boundaries that
                align with gold morpheme boundaries from UniSegments.
        """
        self.lexicon = lex or {}
        self.mwe=mwe or set()
        self.ne_gaz = ne_gaz or {}
        self.token_bigram = tok_big or {}
        self.lm_token_prob = lm_tok_pro
        self.paragraph_lang=par_lan
        self.gamma_boundary = gam_bou
        self.mu_morph = mu_mor
        self.prefix_reward = pre_rew
        self.suffix_reward=suf_rew
        self.space_penalty = spa_pen
        self.email_reward=ema_rew
        self.url_reward = url_rew
        self.hashtag_reward=has_rew
        self.morph_encoder = None
        self.morphology_kwargs=mor_kwa or {}
        self.uniseg_reward=uni_rew
        self._uniseg_loader=UniSegLoader(uni_roo) if uni_roo else None

def char_ngrams(s,n=(2,3, 4)):
    """Extracts character n-grams of specified orders from a string.
    
    Optimized version with caching and efficient string operations.
    Fully Unicode-compatible: handles all Unicode characters including
    emoji,CJK characters, Arabic,etc. String slicing works at the
    code point level, ensuring correct behavior with multi-byte characters.

    Args:
        s (str): The input string (Unicode-compatible).
        n (tuple): A tuple of integers specifying the n-gram orders to extract.

    Returns:
        Counter: A counter mapping each n-gram to its frequency in the string.
        
    Examples:
        >>> char_ngrams("café", n=(2,3))
        Counter({'ca': 1, 'af': 1,'fé': 1, 'caf': 1,'afé': 1})
        >>> char_ngrams("北京", n=(2,))
        Counter({'北京': 1})
    """
    cac_key=(s, n) if isinstance(n,tuple) else (s, tuple(n))
    if cac_key in _ngram_cache:
        return _ngram_cache[cac_key].copy()
    s_len = len(s)
    if s_len == 0:
        return Counter()
    val_ord=[k for k in n if k <= s_len]
    if not val_ord:
        return Counter()
    fea={}
    for k in val_ord:
        max_i = s_len - k + 1
        for i in range(max_i):
            ngr = s[i:i + k]
            fea[ngr] = fea.get(ngr, 0) + 1
    res=Counter(fea)
    if len(_ngram_cache) < _cache_max_size:
        _ngram_cache[cac_key] = res.copy()
    elif len(_ngram_cache) >= _cache_max_size:
        key_to_rem = list(_ngram_cache.keys())[:_cache_max_size // 2]
        for key in key_to_rem:
            _ngram_cache.pop(key, None)
        _ngram_cache[cac_key] = res.copy()
    return res