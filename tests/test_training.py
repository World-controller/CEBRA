from copy import deepcopy
import math
import random

import numpy as np
import pytest
import torch

from cebra_training import (TrainingConfig, training_spec, split_ids, prepare_records,
                            make_batch, forward_batch, sequence_gains, orthogonality,
                            training_loss, train_model)
from cebra_neural import NeuralCAES, load_checkpoint
from cebra_vectors import BGE_PREFIX


def row(qid='q'):
    return {'id':qid,'query':qid,'oracle':['a','b'],
            '0':{'query':'first','docs':[{'id':'a'},{'id':'b'},{'id':'a//alias'},{'id':'x','label':'<TERMINATE>'}]},
            '1':{'query':'next','docs':[{'id':'a'},{'id':'b'}]}}


def test_exact_question_split_and_disjointness():
    ids=[str(i) for i in range(14576)]
    train,val=split_ids(ids)
    assert (len(train),len(val)) == (13118,1458)
    assert not set(train)&set(val) and set(train+val)==set(ids)
    expected=sorted(ids); random.Random(42).shuffle(expected)
    assert val==expected[:math.ceil(len(ids)*.1)]
    assert split_ids(ids[::-1]) == (train,val)
    assert [len(x) for x in split_ids([str(i) for i in range(4811)])] == [4329,482]


@pytest.mark.parametrize('ids',[[],['one'],['a','a'],['','a']])
def test_invalid_training_question_ids(ids):
    with pytest.raises(ValueError):split_ids(ids)


def test_oracle_round_snapshot_vs_sequence_and_disjoint_gold_pairs():
    spec=training_spec(row())
    assert [gain for _,gain in spec['rounds'][0]] == [.5,.5,.5,0.]
    assert spec['states'] == [[],[0,1]]
    assert spec['seq_targets'] == [.5,.5,0.,0.,0.,0.]
    assert spec['seq_positive_indices']==[0,1]
    assert spec['seq_orth_pairs']==[(0,1)]
    assert spec['duplicates'][1]==[True,True]
    # Same gold fact under an alias is never repelled.
    assert spec['gold_positions']==[0,1,2]
    edited=deepcopy(row())
    for doc in edited['0']['docs']:
        if doc.get('label')!='<TERMINATE>':
            doc['label']='<FINISH>'
        doc.update(info='changed',rank=100)
    assert training_spec(edited)==spec


def test_compound_gold_overlap_not_repulsed():
    sample={'id':'q','query':'q','oracle':['a','b','c'],'0':{'docs':[{'id':'a//b'},{'id':'b//c'}]}}
    spec=training_spec(sample)
    assert len(spec['seq_positive_indices'])==2
    assert spec['seq_orth_pairs']==[]


def test_sequence_teacher_forcing_and_state_gradients():
    p=torch.full((1,6,384),.5,requires_grad=True)
    w=torch.full((1,384),1/384)
    spec=training_spec(row())
    pred,target=sequence_gains(p,w,[spec])
    assert torch.allclose(pred,torch.tensor([.5,0.,0.,0.,0.,0.]),atol=1e-6)
    assert torch.equal(target,torch.tensor([.5,.5,0.,0.,0.,0.]))
    # A residual positive above previous p must backpropagate through that p.
    pp=torch.stack([torch.full((384,),.2),torch.full((384,),.7)]).unsqueeze(0).requires_grad_()
    two=training_spec({'id':'q','query':'q','oracle':['a','b'],'0':{'docs':[{'id':'a'},{'id':'b'}]}})
    values,_=sequence_gains(pp,w,[two]); values[1].backward()
    assert (pp.grad[0,0]<0).all() and (pp.grad[0,1]>0).all()


def test_orth_loss_formula_gradients_and_empty_pairs():
    p=torch.tensor([[[1.,0.],[0.,1.],[1.,1.]]],requires_grad=True)
    specs=[{'seq_orth_pairs':[(0,1),(0,2)]}]
    orth,count=orthogonality(p,specs)
    assert count==2 and torch.allclose(orth,torch.tensor(math.sqrt(.5)/2))
    pred=torch.tensor([.2,.6],requires_grad=True); target=torch.tensor([0.,.5])
    loss,main,aux,_=training_loss(pred,target,p,specs,.02)
    assert torch.allclose(main,((pred-target)**2).mean())
    assert torch.equal(loss,main+.02*aux)
    loss.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    zero,n=orthogonality(p,[{'seq_orth_pairs':[]}])
    assert zero.item()==0 and zero.requires_grad and n==0


class Encoder:
    def encode(self,texts):
        assert all(t.startswith(BGE_PREFIX) for t in texts)
        return np.asarray([np.eye(1,768,k=sum(map(ord,t))%768,dtype=np.float32)[0] for t in texts]).reshape(-1,768)


class Store:
    def lookup(self,ids):
        return np.asarray([np.eye(1,768,k=sum(map(ord,t))%768,dtype=np.float32)[0] for t in ids]).reshape(-1,768)


def test_round_entry_forward_identical_state_for_two_gold_in_first_round():
    records,vectors=prepare_records([row()],Encoder())
    specs,arrays=make_batch(records,[0],vectors,Store())
    model=NeuralCAES()
    pred,target,p,w=forward_batch(model,arrays,specs,'round')
    assert torch.equal(pred[:4],(p[0,:4]*w[0]).sum(-1))
    assert torch.equal(pred[-2:],torch.zeros(2))
    assert torch.equal(target,torch.tensor([.5,.5,.5,0.,0.,0.]))


@pytest.mark.parametrize('mode,orth',[('round',0.),('sequential',.02)])
def test_cpu_training_checkpoint_internal_selection_and_reload(tmp_path,mode,orth):
    rows=[row(str(i)) for i in range(12)]
    config=TrainingConfig(epochs=2,batch_size=4,oracle_update=mode,orth_lambda=orth)
    output=tmp_path/'training'
    summary=train_model(rows,Store(),Encoder(),output,config)
    assert summary['epochs_run']==2 and summary['checkpoint_reload_max_abs_error']==0
    assert (summary['train_questions'],summary['val_questions'])==(10,2)
    import json
    history=[json.loads(line) for line in (output/'epochs.jsonl').read_text().splitlines()]
    assert summary['best_epoch']==min(history,key=lambda x:x['val_mse'])['epoch']
    model,checkpoint=load_checkpoint(output/'best.pt')
    assert checkpoint['training']['orth_lambda']==orth
    assert checkpoint['training']['oracle_update']==mode
    assert checkpoint['training']['validation_oracle_update']=='round'
    assert checkpoint['training']['selection_metric']=='val_mse'
    assert not set(checkpoint['training']['train_ids'])&set(checkpoint['training']['val_ids'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    with pytest.raises(ValueError,match='already exists'):
        train_model(rows,Store(),Encoder(),output,config)


def test_query_only_synthetic_marker_survives_training_checkpoint(tmp_path):
    encoder=Encoder(); encoder.metadata={'synthetic_vectors':True}
    store=Store(); store.metadata={'synthetic_vectors':False}
    summary=train_model([row(str(i)) for i in range(3)],store,encoder,tmp_path/'training',TrainingConfig(epochs=1))
    _,checkpoint=load_checkpoint(tmp_path/'training/best.pt')
    assert checkpoint['training']['synthetic_vectors'] is True
    assert summary['synthetic_vectors'] is True
