#!/usr/bin/env python3
"""Paper CAES with geometric/trajectory inputs and threshold-only BAOS."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def new_output(path, inputs=()):
    path = Path(path)
    if path.resolve() in {Path(p).resolve() for p in inputs}:
        raise ValueError('Output must not overwrite an input.')
    if path.exists():
        raise ValueError(f'Output already exists: {path}. Choose a new output path.')


def encoder_from_args(args):
    from cebra_vectors import QueryCache, FrozenBGEEncoder
    if getattr(args,'query_cache',None):
        return QueryCache(args.query_cache)
    return FrozenBGEEncoder(device=args.encoder_device,local_files_only=args.local_files_only)


def resolve_model(args):
    from cebra_data import read_json, sha256
    from cebra_neural import load_checkpoint
    config = read_json(args.config) if getattr(args,'config',None) else None
    if config:
        if config.get('schema_version') != 2 or config.get('caes_type') != 'neural_submodular':
            raise ValueError('A version-2 trajectory-aware neural dataset configuration is required.')
        path = (args.config.parent / config['model']).resolve()
        if config.get('model_sha256') != sha256(path):
            raise ValueError('Configuration/model checksum mismatch.')
    else:
        path = args.model.resolve()
    model, checkpoint = load_checkpoint(path,device=args.device)
    metadata = {**checkpoint['training'],'model_sha256':sha256(path)}
    sidecar = Path(str(path)+'.meta.json')
    if sidecar.exists():
        extra = read_json(sidecar)
        if extra.get('model_sha256') != sha256(path):
            raise ValueError('Checkpoint metadata/model checksum mismatch.')
        if 'input_sha256' in extra:
            metadata['input_sha256'] = extra['input_sha256']
    return path, model, metadata, config


def runtime_from_args(args,model):
    from cebra_neural import NeuralCAESRuntime
    from cebra_vectors import EmbeddingStore
    return NeuralCAESRuntime(model,EmbeddingStore(args.vectors),encoder_from_args(args))


def provenance(args,model_path=None,metadata=None,lock=None):
    from cebra_data import sha256, read_json
    from cebra_neural import MODEL_CONFIG
    vector_meta = read_json(args.vectors/'metadata.json') if getattr(args,'vectors',None) else {}
    query_meta = read_json(args.query_cache/'READY.json') if getattr(args,'query_cache',None) else {}
    return {'command':args.command,'input_sha256':sha256(args.fpath),
            'caes_type':'neural_submodular','model_config':MODEL_CONFIG,
            'synthetic_vectors':any(bool(value.get('synthetic_vectors',False))
                                    for value in (vector_meta,query_meta,metadata or {},lock or {})),
            'model_sha256':sha256(model_path) if model_path else None}


def train(args):
    from cebra_data import load_rows, sha256, write_json
    from cebra_training import TrainingConfig, train_model
    from cebra_vectors import EmbeddingStore
    new_output(args.output,[args.fpath,args.vectors])
    config = TrainingConfig(**{name:getattr(args,name) for name in TrainingConfig.__dataclass_fields__})
    summary = train_model(load_rows(args.fpath,gold=True),EmbeddingStore(args.vectors),
                          encoder_from_args(args),args.output,config,device=args.device)
    path=args.output/'best.pt'
    write_json(Path(str(path)+'.meta.json'),{**provenance(args,path,summary),'summary':summary})
    print(f'Best checkpoint: {path}; reload max error: {summary["checkpoint_reload_max_abs_error"]}')


def check_calibration_manifest(args,rows,metadata):
    from cebra_data import read_json, sha256, question_id
    manifest=read_json(args.split_manifest)
    if manifest.get('split')!='calibration' or manifest.get('sha256')!=sha256(args.fpath):
        raise ValueError('A matching calibration-only split manifest is required.')
    ids=[question_id(row) for row in rows]
    if not all(ids) or len(set(ids))!=len(ids) or manifest.get('question_ids')!=ids:
        raise ValueError('Calibration IDs must be unique and match the ordered manifest.')
    if manifest.get('samples')!=len(rows):
        raise ValueError('Calibration sample count mismatch.')
    if set(ids)&set(metadata.get('train_ids',[])+metadata.get('val_ids',[])):
        raise ValueError('Calibration overlaps internal training/validation IDs.')
    if sha256(args.fpath)==metadata.get('input_sha256'):
        raise ValueError('Training input cannot also be calibration input.')
    return manifest


def calibrate(args):
    import json
    import cebra_baos as baos
    from cebra_data import load_rows, clean_sample, sha256, write_json
    path,model,metadata,_=resolve_model(args)
    new_output(args.output,[args.fpath,path,args.split_manifest])
    rows=load_rows(args.fpath,gold=True)
    manifest=check_calibration_manifest(args,rows,metadata)
    rows=[clean_sample(row) for row in rows]
    curve=baos.calibrate_rows(rows,model=runtime_from_args(args,model))
    lock={'schema_version':2,**provenance(args,path,metadata),**curve,'dataset':manifest.get('dataset'),
          'split_manifest_sha256':sha256(args.split_manifest),
          'calibration_ids':manifest['question_ids'],'budget_reference':3,
          'max_recall_drop':.01,'K_ref':curve['budget_only_metrics']['final_context_k'],
          'test_data_used_for_selection':False,'baos_protocol':baos.PROTOCOL,
          'threshold_grid':baos.threshold_grid()}
    write_json(args.output,lock)
    print(json.dumps({'selected':curve['selected'],'K_ref':lock['K_ref']},indent=2))


def retain(args):
    import cebra_baos as baos
    from cebra_data import load_rows, read_json, write_rows, write_json, clean_sample, question_id, sha256
    path,model,metadata,config=resolve_model(args)
    inputs=[args.fpath,path]+([args.lock] if args.lock else [])
    new_output(args.output,inputs)
    sidecar=Path(str(args.output)+'.meta.json'); new_output(sidecar,inputs)
    rows=load_rows(args.fpath)
    lock=None
    if args.lock:
        lock=read_json(args.lock)
        if (lock.get('schema_version')!=2 or lock.get('model_sha256')!=sha256(path)
                or lock.get('baos_protocol')!=baos.PROTOCOL):
            raise ValueError('Calibration lock/model/protocol mismatch.')
        if set(question_id(row) for row in rows)&set(lock.get('calibration_ids',[])):
            raise ValueError('Retention input overlaps calibration IDs; use disjoint evaluation input.')
        point=lock['selected']
    elif config:
        if config.get('baos_protocol')!=baos.PROTOCOL:
            raise ValueError('Dataset configuration BAOS protocol mismatch.')
        point=config['operating_point']
    else:
        raise ValueError('Custom neural models require --lock; --config supplies a locked point.')
    threshold=baos.threshold_from_point(point)
    runtime=runtime_from_args(args,model)
    write_rows(args.output,(baos.replay_sample_calibrated(clean_sample(row),model=runtime,threshold=threshold) for row in rows))
    write_json(sidecar,{**provenance(args,path,metadata,lock),'operating_point':point,'baos_protocol':baos.PROTOCOL,
                       'output_sha256':sha256(args.output),'samples':len(rows),
                       'calibration_lock_sha256':sha256(args.lock) if args.lock else None})
    print(f'Wrote {len(rows)} questions to {args.output}')


def evaluate(args):
    from cebra_data import load_rows, retrieval_metrics, write_json, read_json
    new_output(args.output,[args.fpath])
    rows=load_rows(args.fpath)
    if any(not isinstance(row.get('oracle_ids',row.get('oracle')),list) for row in rows):
        raise ValueError('Recall evaluation requires oracle or oracle_ids; retention does not.')
    metrics=retrieval_metrics(rows)
    sidecar=Path(str(args.fpath)+'.meta.json')
    metadata=read_json(sidecar) if sidecar.exists() else {}
    metrics['synthetic_vectors']=bool(metadata.get('synthetic_vectors',False))
    write_json(args.output,metrics)
    print(metrics)


def encode_chunks(args):
    import json
    from cebra_vectors import FrozenBGEEncoder, chunk_input, save_chunk_store
    new_output(args.output,[args.fpath])
    rows=[json.loads(line) for line in args.fpath.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows or any(not row.get('id') for row in rows):
        raise ValueError('Corpus rows require id, optional title, and text.')
    ids=[str(row['id']) for row in rows]
    if len(ids)!=len(set(ids)):
        raise ValueError('Corpus IDs must be unique; resolve inconsistent duplicates before encoding.')
    encoder=FrozenBGEEncoder(device=args.encoder_device,local_files_only=args.local_files_only)
    vectors=encoder.encode([chunk_input(row) for row in rows],batch_size=args.batch_size)
    save_chunk_store(args.output,ids,vectors,dataset=args.dataset)


def encode_queries(args):
    from cebra_data import load_rows, question_text, subquery, occurrences
    from cebra_vectors import BGE_PREFIX, FrozenBGEEncoder, save_query_cache
    new_output(args.output,[args.fpath])
    rows=load_rows(args.fpath)
    texts=list(dict.fromkeys(text for row in rows for text in
                             [question_text(row),*[subquery(row,t) for t,_,_ in occurrences(row)]]))
    encoder=FrozenBGEEncoder(device=args.encoder_device,local_files_only=args.local_files_only)
    vectors=encoder.encode([BGE_PREFIX+text for text in texts],batch_size=args.batch_size)
    save_query_cache(args.output,texts,vectors)


def parser():
    p=argparse.ArgumentParser(description='CEBRA: trajectory-aware neural CAES and 103-point threshold-only BAOS.',allow_abbrev=False)
    sub=p.add_subparsers(dest='command',required=True)
    for name,function,help_text in [
        ('train',train,'Train the frozen-vector coverage MLP with question-disjoint 90/10 validation.'),
        ('calibrate',calibrate,'Cal-only 103-point F_strict -> F_recall -> H selection against B=3.'),
        ('retain',retain,'Round-entry neural scoring; retain eligible candidates iff gain >= locked threshold.'),
        ('evaluate',evaluate,'Evaluate oracle recall, full coverage, unique chunks, words, empty contexts and duplicates.'),
        ('encode-chunks',encode_chunks,'Explicit offline preparation: corpus id/title/text -> FP16 chunk vectors.'),
        ('encode-queries',encode_queries,'Explicit query/subquery FP32 cache with BGE_PREFIX.'),
    ]:
        cmd=sub.add_parser(name,help=help_text,description=help_text,allow_abbrev=False)
        cmd.add_argument('--fpath',type=Path,required=True,help='Input trajectory JSONL (corpus JSONL for encode-chunks).')
        cmd.add_argument('--output',type=Path,required=True,help='New output file, or new directory for train/encode commands.')
        cmd.set_defaults(func=function)
        if name in {'train','calibrate','retain'}:
            cmd.add_argument('--vectors',type=Path,required=True,help='Existing pinned BGE-base FP16 chunk-store directory.')
            cmd.add_argument('--query-cache',type=Path,help='Existing prefix-isolated FP32 query/subquery cache; no encoder load.')
            cmd.add_argument('--device',default='cpu',help='Coverage MLP device, default cpu.')
        if name != 'evaluate':
            cmd.add_argument('--encoder-device',default='cpu',help='Frozen encoder device (ignored with --query-cache).')
            cmd.add_argument('--local-files-only',action='store_true',help='Never download encoder files.')
        if name.startswith('encode-'):
            cmd.add_argument('--batch-size',type=int,default=128)
        if name=='encode-chunks':
            cmd.add_argument('--dataset',default='custom')
        if name in {'calibrate','retain'}:
            group=cmd.add_mutually_exclusive_group(required=True)
            group.add_argument('--config',type=Path,help='Version-2 neural dataset config; relative model path.')
            group.add_argument('--model',type=Path,help='Trajectory-aware 5382-input neural .pt checkpoint.')
        if name=='calibrate':
            cmd.add_argument('--split-manifest',type=Path,required=True,help='Calibration split, SHA-256, count, ordered question IDs.')
            cmd.add_argument('--budget',type=int,choices=[3],default=3)
        if name=='retain':
            cmd.add_argument('--lock',type=Path,help='Cal-only BAOS lock; otherwise use the config point.')
        if name=='train':
            for flag,type_,default in [('epochs',int,20),('batch-size',int,32),('lr',float,.001),
                                      ('weight-decay',float,.0001),('seed',int,42),('patience',int,0)]:
                cmd.add_argument('--'+flag,type=type_,default=default)
            cmd.add_argument('--oracle-update',choices=['round','sequential'],default='round',help='Training only; validation/inference remain round-entry.')
            cmd.add_argument('--orth-lambda',type=float,default=0.,help='Disjoint-gold cosine penalty; paper Hotpot-trained transfer model: 0.002.')
    return p


def main(argv=None):
    p=parser(); args=p.parse_args(argv)
    try:
        args.func(args)
    except (ValueError,KeyError,OSError,ImportError) as error:
        p.exit(2,f'CEBRA error: {error}\n')


if __name__=='__main__':
    main()
