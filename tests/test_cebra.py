import json
from pathlib import Path
import subprocess
import sys
from copy import deepcopy

import numpy as np
import pytest

import cebra
from cebra_data import load_rows, occurrences, question_text, subquery, sha256, write_json, retrieval_metrics, budget_only_replay
from cebra_neural import NeuralCAES, save_checkpoint, load_checkpoint
from cebra_vectors import save_chunk_store, save_query_cache

ROOT=Path(__file__).resolve().parents[1]


def cli(args,check=True):
    result=subprocess.run([sys.executable,str(ROOT/'src/cebra.py'),*map(str,args)],cwd=ROOT,capture_output=True,text=True)
    if check:assert result.returncode==0,result.stdout+result.stderr
    return result


@pytest.mark.parametrize('command',['','train','calibrate','retain','evaluate','encode-chunks','encode-queries'])
def test_public_help(command):
    result=cli(([command] if command else [])+['--help'])
    assert 'CEBRA' in result.stdout or 'usage:' in result.stdout


@pytest.fixture
def assets(tmp_path):
    rows=[row for split in ['train','calibration','test'] for row in load_rows(ROOT/f'examples/smoke/{split}.jsonl')]
    ids=list(dict.fromkeys(doc['id'] for row in rows for _,_,doc in occurrences(row)))
    texts=list(dict.fromkeys(t for row in rows for t in [question_text(row),*[subquery(row,k) for k,_,_ in occurrences(row)]]))
    rng=np.random.default_rng(123)
    def v(n):
        x=rng.normal(size=(n,768)).astype(np.float32)
        return x/np.linalg.norm(x,axis=1,keepdims=True)
    save_chunk_store(tmp_path/'vectors',ids,v(len(ids)),synthetic=True)
    save_query_cache(tmp_path/'queries',texts,v(len(texts)),synthetic=True)
    save_checkpoint(tmp_path/'model.pt',NeuralCAES())
    common=['--vectors',str(tmp_path/'vectors'),'--query-cache',str(tmp_path/'queries')]
    return tmp_path,common


def test_cli_cpu_end_to_end_round_train_calibrate_retain_evaluate(assets):
    tmp,common=assets
    cebra.main(['train','--fpath',str(ROOT/'examples/smoke/train.jsonl'),'--output',str(tmp/'training'),
                '--epochs','1','--batch-size','4',*common])
    model=['--model',str(tmp/'training/best.pt')]
    cebra.main(['calibrate','--fpath',str(ROOT/'examples/smoke/calibration.jsonl'),
                '--split-manifest',str(ROOT/'examples/smoke/calibration.manifest.json'),
                '--output',str(tmp/'lock.json'),*model,*common])
    lock=json.loads((tmp/'lock.json').read_text())
    assert len(lock['candidates'])==103 and lock['synthetic_vectors']
    assert lock['selected']['min_keep_per_iter']==0
    cebra.main(['retain','--fpath',str(ROOT/'examples/smoke/test.jsonl'),
                '--lock',str(tmp/'lock.json'),'--output',str(tmp/'retained.jsonl'),*model,*common])
    cebra.main(['evaluate','--fpath',str(tmp/'retained.jsonl'),'--output',str(tmp/'metrics_smoke.json')])
    metrics=json.loads((tmp/'metrics_smoke.json').read_text())
    assert metrics['samples']==len(load_rows(ROOT/'examples/smoke/test.jsonl'))
    assert 0<=metrics['recall']<=1
    assert metrics['duplicate_ratio']==0
    original=load_rows(ROOT/'examples/smoke/test.jsonl'); replay=load_rows(tmp/'retained.jsonl')
    for a,b in zip(original,replay):
        assert [(t,j,d['id']) for t,j,d in occurrences(a)]==[(t,j,d['id']) for t,j,d in occurrences(b)]
    before=(tmp/'retained.jsonl').read_bytes()
    with pytest.raises(SystemExit):
        cebra.main(['retain','--fpath',str(ROOT/'examples/smoke/test.jsonl'),
                    '--lock',str(tmp/'lock.json'),'--output',str(tmp/'retained.jsonl'),*model,*common])
    assert (tmp/'retained.jsonl').read_bytes()==before


@pytest.mark.parametrize('dataset,threshold',[('hotpotqa',.1),('2wiki',.0005),('musique',.01)])
def test_bundled_neural_config_and_real_weights(dataset,threshold):
    config=json.loads((ROOT/f'configs/{dataset}.json').read_text())
    path=ROOT/'configs'/config['model']
    assert config['model_sha256']==sha256(path)
    model,checkpoint=load_checkpoint(path)
    assert checkpoint['model_config']['uniform_weights']
    assert checkpoint['model_config']['input_dim']==5382
    assert config['operating_point']=={'threshold':threshold,'tier':'F_strict'}
    assert config['calibration_metrics']['duplicate_ratio']==0
    expected_source='2wiki_train_14576' if dataset in {'hotpotqa','musique'} else 'hotpotqa_train_4811'
    assert checkpoint['training']['source']==expected_source
    assert checkpoint['training']['orth_lambda']==(.002 if dataset=='2wiki' else 0.)


@pytest.mark.parametrize('case',['wrong-split','wrong-ids','wrong-count','overlap','wrong-hash'])
def test_calibration_manifest_gate_before_scoring(tmp_path,case):
    from types import SimpleNamespace
    rows=[{'id':'cal','query':'q','oracle':['a'],'0':{'docs':[{'id':'a'}]}}]
    f=tmp_path/'calibration.jsonl';f.write_text(json.dumps(rows[0])+'\n')
    m={'split':'calibration','sha256':sha256(f),'question_ids':['cal'],'samples':1}
    metadata={'train_ids':[],'val_ids':[]}
    if case=='wrong-split':m['split']='evaluation'
    if case=='wrong-ids':m['question_ids']=['other']
    if case=='wrong-count':m['samples']=2
    if case=='overlap':metadata['val_ids']=['cal']
    if case=='wrong-hash':m['sha256']='bad'
    path=tmp_path/'manifest.json';write_json(path,m)
    with pytest.raises(ValueError):cebra.check_calibration_manifest(SimpleNamespace(fpath=f,split_manifest=path),rows,metadata)


@pytest.mark.parametrize('case',['empty-file','five-rounds','gap','bad-label','missing-id','bad-query'])
def test_bad_trajectory_inputs(tmp_path,case):
    row={'id':'q','query':'q','oracle':['a'],'0':{'docs':[{'id':'a'}]}}
    if case=='five-rounds':row.update({str(i):{'docs':[]} for i in range(5)})
    if case=='gap':row['2']={'docs':[]}
    if case=='bad-label':row['0']['docs'][0]['label']='unknown'
    if case=='missing-id':del row['0']['docs'][0]['id']
    if case=='bad-query':row['query']=[]
    f=tmp_path/'rows.jsonl';f.write_text('' if case=='empty-file' else json.dumps(row))
    with pytest.raises(ValueError):load_rows(f)


def test_neural_mode_has_no_nlp_or_sklearn_dependencies():
    result=subprocess.run([sys.executable,'-c',
        "import sys;sys.path.insert(0,'src'); import cebra,cebra_neural,cebra_training,cebra_baos; "
        "assert not any(x in sys.modules for x in ['sklearn','spacy','evaluation.cmrg_calibrated'])"],
        cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_metric_empty_questions_compound_ids_and_raw_duplicates():
    rows=[{'query':'a','oracle':['g1','g2'],'0':{'docs':[{'id':'g1//g2','text':'three word body','keep_for_qa':True}]},
            '1':{'docs':[{'id':'g1//g2','keep_for_qa':True}]}},
          {'query':'empty','oracle':['g1'],'0':{'docs':[]}}]
    m=retrieval_metrics(rows)
    assert m=={'samples':2,'recall':.5,'full_cov':.5,'final_context_k':.5,'raw_kept_count':1.,
               'words':1.5,'mean_words':1.5,'mean_chars':7.5,'aic_all':None,'aic_span':None,
               'span_samples':None,'yesno_samples':None,
               'duplicate_ratio':.5,'empty_final_context_count':1}


def test_answer_in_context_uses_title_text_and_keeps_empty_questions():
    rows=[{'answer':'The Red-Planet','oracle':['a'],
           '0':{'docs':[{'id':'a','title':'Red','text':'planet mission','keep_for_qa':True}]}},
          {'answer':'YES','oracle':['b'],
           '0':{'docs':[{'id':'b','text':'Yes, it is.','keep_for_qa':True}]}},
          {'answer':'missing','oracle':['c'],'0':{'docs':[]}}]
    metrics=retrieval_metrics(rows)
    assert metrics['samples']==3 and metrics['empty_final_context_count']==1
    assert metrics['recall']==pytest.approx(2/3)
    assert metrics['aic_all']==pytest.approx(2/3)
    assert metrics['aic_span']==.5
    assert metrics['span_samples']==2 and metrics['yesno_samples']==1
    assert metrics['words']==pytest.approx(2)
    assert metrics['mean_chars']==pytest.approx((18+11)/3)


def test_argument_defaults_and_stable_mode():
    args=cebra.parser().parse_args(['train','--fpath','training.jsonl','--output','new','--vectors','vectors'])
    assert (args.epochs,args.seed,args.batch_size,args.oracle_update,args.orth_lambda)==(20,42,32,'round',0.)
    args=cebra.parser().parse_args(['train','--fpath','training.jsonl','--output','new','--vectors','vectors',
                                   '--oracle-update','sequential','--orth-lambda','0.02'])
    assert args.oracle_update=='sequential' and args.orth_lambda==.02


@pytest.mark.parametrize('source',['chunks','queries','checkpoint','lock'])
def test_synthetic_provenance_is_union_of_all_assets(tmp_path,source):
    from types import SimpleNamespace
    f=tmp_path/'rows.jsonl'; f.write_text('{}\n')
    vector_dir,query_dir=tmp_path/'vectors',tmp_path/'queries'
    write_json(vector_dir/'metadata.json',{'synthetic_vectors':source=='chunks'})
    write_json(query_dir/'READY.json',{'synthetic_vectors':source=='queries'})
    args=SimpleNamespace(fpath=f,command='retain',vectors=vector_dir,query_cache=query_dir)
    metadata={'synthetic_vectors':source=='checkpoint'}
    lock={'synthetic_vectors':source=='lock'}
    assert cebra.provenance(args,metadata=metadata,lock=lock)['synthetic_vectors']


def test_evaluate_preserves_synthetic_input_marker(tmp_path):
    f=tmp_path/'retained.jsonl'
    f.write_text(json.dumps({'query':'q','oracle':['a'],'0':{'docs':[]}})+'\n')
    write_json(Path(str(f)+'.meta.json'),{'synthetic_vectors':True})
    cebra.main(['evaluate','--fpath',str(f),'--output',str(tmp_path/'metrics_smoke.json')])
    assert json.loads((tmp_path/'metrics_smoke.json').read_text())['synthetic_vectors'] is True


def test_arbitrary_encoder_path_override_not_allowed():
    with pytest.raises(SystemExit):
        cebra.parser().parse_args(['encode-queries','--fpath','rows.jsonl','--output','out',
                                   '--encoder-path','some-other-768-model'])
