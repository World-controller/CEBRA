"""Question-disjoint training of the coverage MLP, never of the BGE encoder.

Default: unweighted occurrence MSE with Oracle round-entry states. Optional
sequential teacher forcing updates after each true-positive occurrence; only
training changes. Validation and production always use round-entry states.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from cebra_data import question_id, question_text, subquery, occurrences, gamma, delta, write_json
from cebra_neural import NeuralCAES, structural_features, save_checkpoint, load_checkpoint
from cebra_vectors import BGE_PREFIX, EMBED_DIM


@dataclass
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 32  # questions, not candidate occurrences
    lr: float = .001
    weight_decay: float = .0001
    seed: int = 42
    patience: int = 0
    oracle_update: str = "round"
    orth_lambda: float = 0.0

    def validate(self):
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 0:
            raise ValueError("Positive epochs/batch_size and nonnegative patience required.")
        if self.oracle_update not in {"round", "sequential"}:
            raise ValueError("oracle_update must be round or sequential.")
        if not all(math.isfinite(v) for v in (self.lr,self.weight_decay,self.orth_lambda)):
            raise ValueError("Training hyperparameters must be finite.")
        if self.lr <= 0 or self.weight_decay < 0 or self.orth_lambda < 0:
            raise ValueError("Invalid learning rate/regularization coefficient.")


def split_ids(ids, seed=42):
    if len(ids) < 2 or len(ids) != len(set(ids)) or not all(ids):
        raise ValueError("Training needs at least two unique, nonempty question IDs.")
    ordered = sorted(ids)
    random.Random(seed).shuffle(ordered)
    nval = math.ceil(len(ordered) * .1)
    return ordered[nval:], ordered[:nval]


def training_spec(sample):
    """Gold is supervision only; structural inputs use the observable trajectory."""
    entries = occurrences(sample)
    ids = [str(doc["id"]) for _, _, doc in entries]
    gold = {str(key) for key in sample["oracle"]}
    kept, kept_instances = set(), []
    states, rounds, duplicates, offset = [], [], [], 0
    for t in range(4):
        if str(t) not in sample:
            break
        docs = sample[str(t)]["docs"]
        states.append(list(kept_instances))
        rounds.append([(offset+j, delta(str(doc["id"]),kept,gold)) for j,doc in enumerate(docs)])
        duplicates.append([str(doc["id"]) in kept for doc in docs])
        # Update the Oracle only after every target in this round is fixed.
        for j, doc in enumerate(docs):
            key = str(doc["id"])
            if delta(key, kept, gold) > 0:
                kept.add(key)
                kept_instances.append(offset+j)
        offset += len(docs)

    sequential_kept, positives, targets, seq_duplicates = set(), [], [], []
    hits = [gamma(key,gold) for key in ids]
    for i,key in enumerate(ids):
        gain = delta(key,sequential_kept,gold)
        targets.append(gain)
        seq_duplicates.append(key in sequential_kept)
        if gain > 0:
            positives.append(i)
            sequential_kept.add(key)
    pairs = [(a,b) for j,a in enumerate(positives) for b in positives[j+1:]
             if hits[a] and hits[b] and hits[a].isdisjoint(hits[b])]
    first = {}
    for i,key in enumerate(ids):
        first.setdefault(key,i)
    return {"question_id": question_id(sample), "query":question_text(sample),
            "subqueries":[subquery(sample,t) for t,_,_ in entries], "ids":ids,
            "states":states, "rounds":rounds, "duplicates":duplicates,
            "scalars":structural_features(sample).tolist(),
            "gold_positions":[i for key,i in first.items() if gamma(key,gold)],
            "seq_targets":targets,"seq_duplicates":seq_duplicates,
            "seq_positive_indices":positives,"seq_orth_pairs":pairs}


def prepare_records(rows, encoder):
    records = [training_spec(row) for row in rows]
    texts = list(dict.fromkeys(text for record in records for text in [record['query'],*record['subqueries']]))
    values = encoder.encode([BGE_PREFIX + text for text in texts])
    if values.shape != (len(texts),EMBED_DIM) or not np.isfinite(values).all():
        raise ValueError("Invalid frozen query/subquery vectors.")
    return records, dict(zip(texts,values))


def make_batch(records, indices, vectors, store, device="cpu"):
    specs = [records[i] for i in indices]
    width = max(1,max(len(s['ids']) for s in specs))
    maxdocs = max(1,max((len(r) for s in specs for r in s['rounds']),default=0))
    ec = np.zeros((len(specs),width,EMBED_DIM),np.float32)
    esub = np.zeros_like(ec)
    scalars = np.zeros((len(specs),width,4),np.float32)
    states = np.zeros((len(specs),4,width),bool)
    candidates = np.zeros((len(specs),4,maxdocs),np.int64)
    targets = np.zeros_like(candidates,np.float32)
    valid = np.zeros_like(candidates,bool)
    duplicates = np.zeros_like(valid)
    for b,spec in enumerate(specs):
        n = len(spec['ids'])
        ec[b,:n] = store.lookup(spec['ids'])
        scalars[b,:n] = np.asarray(spec['scalars'],np.float32).reshape(-1,4)
        if n:
            esub[b,:n] = np.stack([vectors[text] for text in spec['subqueries']])
        for t,entries in enumerate(spec['rounds']):
            states[b,t,spec['states'][t]] = True
            for j,(idx,target) in enumerate(entries):
                candidates[b,t,j],targets[b,t,j],valid[b,t,j] = idx,target,True
                duplicates[b,t,j] = spec['duplicates'][t][j]
    eq = np.stack([vectors[s['query']] for s in specs])
    arrays = [torch.from_numpy(x).to(device) for x in (eq,ec,states,candidates,targets,valid,esub,duplicates,scalars)]
    return specs,arrays


def sequence_gains(p,w,specs):
    batch,width,dim = p.shape
    maxpos = max(1,max(len(s['seq_positive_indices']) for s in specs))
    indices = np.zeros((batch,maxpos),np.int64)
    prior = np.zeros((batch,width,maxpos),bool)
    targets = np.zeros((batch,width),np.float32)
    valid = np.zeros_like(targets,bool)
    duplicate = np.zeros_like(valid)
    for b,spec in enumerate(specs):
        n,pos = len(spec['ids']),spec['seq_positive_indices']
        targets[b,:n],valid[b,:n],duplicate[b,:n] = spec['seq_targets'],True,spec['seq_duplicates']
        indices[b,:len(pos)] = pos
        if pos:
            prior[b,:n,:len(pos)] = np.arange(n)[:,None] > np.asarray(pos)[None,:]
    idx,mask,target,valid_t,dup = [torch.from_numpy(x).to(p.device) for x in (indices,prior,targets,valid,duplicate)]
    selected = torch.gather(p,1,idx[:,:,None].expand(-1,-1,dim))
    # No detach: gradients pass through the selected representations and max.
    m = torch.where(mask[:,:,:,None],selected[:,None,:,:],0.).amax(2)
    pred = (torch.relu(p-m)*w[:,None,:]).sum(-1).masked_fill(dup,0.)
    return pred[valid_t],target[valid_t]


def forward_batch(model,arrays,specs,oracle_update="round"):
    eq,ec,states,candidates,targets,valid,esub,duplicates,scalars = arrays
    p,w = model.representations(eq,ec,esub,scalars)
    if oracle_update == "sequential":
        pred,target = sequence_gains(p,w,specs)
        return pred,target,p,w
    if oracle_update != "round":
        raise ValueError("Unknown Oracle update convention.")
    predictions=[]
    for t in range(4):
        m = torch.where(states[:,t,:,None],p,torch.zeros_like(p)).amax(1)
        candidates_p = torch.gather(p,1,candidates[:,t,:,None].expand(-1,-1,model.hidden_dim))
        residual = torch.relu(candidates_p-m[:,None,:]).masked_fill(duplicates[:,t,:,None],0.)
        predictions.append((residual*w[:,None,:]).sum(-1))
    return torch.stack(predictions,1)[valid],targets[valid],p,w


def orthogonality(p,specs):
    """Mean cosine of disjoint-gold positive pairs; aliases never repel."""
    triples = [(b,a,c) for b,s in enumerate(specs) for a,c in s['seq_orth_pairs']]
    if not triples:
        return p.sum()*0.,0
    b,a,c = torch.tensor(triples,device=p.device).unbind(1)
    return F.cosine_similarity(p[b,a],p[b,c],dim=-1).mean(),len(triples)


def training_loss(pred,target,p,specs,orth_lambda=0.):
    main = F.mse_loss(pred,target) if pred.numel() else p.sum()*0.
    orth,count = orthogonality(p,specs)
    return main + orth_lambda*orth,main,orth,count


def validate(model,records,indices,vectors,store,config,device="cpu"):
    predicted,gold,cosines,entropies = [],[],[],[]
    pair_sum,pair_n = 0.,0
    model.eval()
    with torch.no_grad():
        for start in range(0,len(indices),config.batch_size):
            specs,arrays = make_batch(records,indices[start:start+config.batch_size],vectors,store,device)
            # Always the inference-compatible round-entry validation objective.
            pred,target,p,w = forward_batch(model,arrays,specs,"round")
            predicted.extend(pred.cpu().tolist()); gold.extend(target.cpu().tolist())
            entropies.extend((-(w*w.clamp_min(1e-12).log()).sum(-1)).cpu().tolist())
            orth,count = orthogonality(p,specs)
            pair_sum += float(orth)*count; pair_n += count
            for b,spec in enumerate(specs):
                ids = spec['gold_positions']
                if len(ids)>1:
                    unit=F.normalize(p[b,ids],dim=-1)
                    upper=torch.triu_indices(len(ids),len(ids),offset=1,device=device)
                    cosines.append(float((unit@unit.T)[upper[0],upper[1]].mean()))
    pred,target = np.asarray(predicted),np.asarray(gold)
    if not len(pred):
        raise ValueError("Internal validation has no candidate occurrences.")
    error=np.abs(pred-target)
    return {"val_mse":float(np.mean(error**2)), "val_mae":float(error.mean()),
            "pos_gain_mae":float(error[target>0].mean()) if (target>0).any() else None,
            "gold_cos":float(np.mean(cosines)) if cosines else None,
            "gold_cosine_question_count":len(cosines),
            "val_orth":pair_sum/pair_n if pair_n else 0.,"val_orth_pair_count":pair_n,
            "w_entropy_mean":float(np.mean(entropies)),
            "val_candidates":len(pred),"val_positive_candidates":int((target>0).sum())},pred


def train_model(rows,store,encoder,output_dir,config=None,device="cpu"):
    config = config or TrainingConfig()
    config.validate()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError("Training output already exists; choose a new directory.")
    train_ids,val_ids = split_ids([question_id(row) for row in rows],config.seed)
    records,vectors = prepare_records(rows,encoder)
    index={s['question_id']:i for i,s in enumerate(records)}
    train_indices,val_indices = [index[k] for k in train_ids],[index[k] for k in val_ids]
    if not any(records[i]['ids'] for i in train_indices):
        raise ValueError("Training split has no candidate occurrences.")
    # Check all lookups before creating an experiment directory.
    store.lookup(list(dict.fromkeys(key for spec in records for key in spec['ids'])))
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    model=NeuralCAES().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    training={**asdict(config),"selection_metric":"val_mse","validation_oracle_update":"round",
              "train_ids":train_ids,"val_ids":val_ids,
              "train_questions":len(train_ids),"val_questions":len(val_ids),
              "encoder_frozen":True,"pos_weight":1.,"state_detached":False,
              "synthetic_vectors":any(bool(getattr(asset,'metadata',{}).get('synthetic_vectors',False))
                                      for asset in (store,encoder))}
    output_dir.mkdir(parents=True,exist_ok=False)
    write_json(output_dir/'training_config.json',training)
    history,best,stale,best_pred = [],float('inf'),0,None
    for epoch in range(1,config.epochs+1):
        started=time.perf_counter(); model.train()
        order=list(train_indices); random.Random(config.seed+epoch).shuffle(order)
        squared,total_loss,count,batches = 0.,0.,0,0
        orth_sum,orth_pairs = 0.,0
        for start in range(0,len(order),config.batch_size):
            specs,arrays=make_batch(records,order[start:start+config.batch_size],vectors,store,device)
            optimizer.zero_grad(set_to_none=True)
            pred,target,p,_=forward_batch(model,arrays,specs,config.oracle_update)
            if not pred.numel():
                continue
            loss,main,orth,npairs=training_loss(pred,target,p,specs,config.orth_lambda)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss.")
            loss.backward(); optimizer.step()
            squared+=float(main.detach())*pred.numel(); count+=pred.numel()
            total_loss+=float(loss.detach()); batches+=1
            orth_sum+=float(orth.detach())*npairs; orth_pairs+=npairs
        metrics,predictions=validate(model,records,val_indices,vectors,store,config,device)
        improved=metrics['val_mse']<best
        row={"epoch":epoch,"train_mse":squared/count,
             "train_loss_batch_mean":total_loss/batches,
             "train_orth":orth_sum/orth_pairs if orth_pairs else 0.,
             **metrics,"best_checkpoint_updated":improved,"seconds":time.perf_counter()-started}
        if improved:
            best,stale,best_pred=metrics['val_mse'],0,predictions.copy()
            save_checkpoint(output_dir/'best.pt',model,epoch=epoch,training=training,metrics=metrics)
        else:
            stale+=1
        history.append(row)
        with (output_dir/'epochs.jsonl').open('a',encoding='utf-8') as stream:
            import json
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        print(row,flush=True)
        if config.patience and stale>=config.patience:
            break
    reloaded,checkpoint=load_checkpoint(output_dir/'best.pt',device)
    reloaded_metrics,reloaded_pred=validate(reloaded,records,val_indices,vectors,store,config,device)
    max_error=float(np.max(np.abs(best_pred-reloaded_pred)))
    if max_error != 0 or reloaded_metrics != checkpoint['metrics']:
        raise RuntimeError("Checkpoint reload must reproduce validation elementwise.")
    summary={"best_epoch":checkpoint['epoch'],"epochs_run":len(history),
             "train_questions":len(train_ids),"val_questions":len(val_ids),
             "selection_metric":"val_mse","validation_oracle_update":"round",
             "checkpoint_reload_max_abs_error":max_error,
             "synthetic_vectors":training['synthetic_vectors'],**reloaded_metrics}
    write_json(output_dir/'summary.json',summary)
    return summary
