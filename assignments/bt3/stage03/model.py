"""Fit left-to-right hmmlearn GMMHMM with explicit sequence boundaries."""
from __future__ import annotations

import time
import numpy as np
from scipy.special import logsumexp
from hmmlearn.hmm import GMMHMM


def temporal_initialization(sequences: list[np.ndarray], states: int, mixtures: int, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Initialize each state from its relative time segment in train utterances."""
    grouped=[[] for _ in range(states)]
    for seq in sequences:
        for j, part in enumerate(np.array_split(seq, states)):
            if len(part): grouped[j].append(part)
    means=np.zeros((states,mixtures,sequences[0].shape[1]))
    covars=np.zeros_like(means)
    weights=np.full((states,mixtures),1/mixtures)
    for j,parts in enumerate(grouped):
        x=np.vstack(parts)
        # Quantile bins on the first coefficient give deterministic, train-only
        # mixture seeds without performing separate optimization per class.
        order=np.argsort(x[:,0],kind="stable")
        for k,indices in enumerate(np.array_split(order,mixtures)):
            chosen=x[indices] if len(indices) else x
            means[j,k]=np.mean(chosen,axis=0)
            covars[j,k]=np.maximum(np.var(chosen,axis=0),floor)
    return means,covars,weights


def fit_class(sequences: list[np.ndarray], spec: dict, cfg: dict, seed: int) -> tuple[GMMHMM, dict]:
    """Fit one class model and return raw EM monitoring and diagnostics."""
    states,mixes=spec["states"],spec["mixtures"]
    means,covars,weights=temporal_initialization(sequences,states,mixes,cfg["initial_variance_floor"])
    model=GMMHMM(n_components=states,n_mix=mixes,covariance_type="diag",random_state=seed,
                 n_iter=cfg["n_iter"],tol=cfg["tol"],implementation="log",
                 init_params="",params="tmcw",covars_prior=cfg["covariance_prior"],
                 covars_weight=cfg["covariance_weight"],verbose=False)
    model.n_features=sequences[0].shape[1]
    model.startprob_=np.r_[1.,np.zeros(states-1)]
    model.transmat_=np.zeros((states,states))
    for j in range(states-1): model.transmat_[j,j:j+2]=[cfg["initial_self_loop"],1-cfg["initial_self_loop"]]
    model.transmat_[-1,-1]=1.
    model.means_=means;model.covars_=covars;model.weights_=weights
    lengths=[len(s) for s in sequences]
    joined=np.concatenate(sequences,axis=0)
    start=time.perf_counter()
    model.fit(joined,lengths)
    elapsed=time.perf_counter()-start
    history=list(model.monitor_.history)
    deltas=[None]+[history[i]-history[i-1] for i in range(1,len(history))]
    stop="max_iter" if len(history)>=cfg["n_iter"] else "tolerance"
    if not history or not np.isfinite(history).all():stop="numerical_failure"
    elif any(d < -1e-5 for d in deltas[1:]):stop="likelihood_decrease"
    allowed=np.eye(states,dtype=bool)|np.eye(states,k=1,dtype=bool)
    if np.any(model.transmat_[~allowed]!=0): raise ValueError("forbidden transition acquired probability")
    for name,array in (("start",model.startprob_),("transition",model.transmat_),("weights",model.weights_),("means",model.means_),("covars",model.covars_)):
        if not np.isfinite(array).all():raise ValueError(f"nonfinite {name}")
    if np.min(model.covars_)<=0:raise ValueError("nonpositive covariance")
    if not np.allclose(model.transmat_.sum(axis=1),1) or not np.allclose(model.weights_.sum(axis=1),1):raise ValueError("probabilities do not sum to one")
    occupancy=np.zeros(states)
    mix_occupancy=np.zeros((states,mixes))
    for seq in sequences:
        posterior=model.predict_proba(seq)
        occupancy+=posterior.sum(axis=0)
        for j in range(states):
            logmix=model._compute_log_weighted_gaussian_densities(seq,j)
            responsibility=np.exp(logmix-logsumexp(logmix,axis=1,keepdims=True))
            mix_occupancy[j]+=(posterior[:,j,None]*responsibility).sum(axis=0)
    score_sum=sum(model.score(seq) for seq in sequences)
    joined_score=model.score(joined,lengths)
    if not np.isclose(score_sum,joined_score,atol=1e-4):raise ValueError("lengths did not preserve utterance boundaries")
    diag={"iterations":len(history),"stop_reason":stop,"fit_seconds":elapsed,"history":history,"deltas":deltas,
          "train_score_after_update":score_sum,"joined_score":joined_score,"state_occupancy":occupancy.tolist(),
          "mixture_occupancy":mix_occupancy.tolist(),
          "min_covariance":float(np.min(model.covars_)),"min_mixture_weight":float(np.min(model.weights_)),
          "min_allowed_transition":float(np.min(model.transmat_[allowed]))}
    return model,diag
