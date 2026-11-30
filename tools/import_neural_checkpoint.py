"""One-time, explicit conversion of a trusted pure-vector research checkpoint.

Only the four coverage tensors are retained. The unused uniform-mode question
weight mapping and path-bearing research configuration are not published.
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from cebra_data import sha256, write_json
from cebra_neural import NeuralCAES, MODEL_CONFIG, save_checkpoint, load_checkpoint


def convert(source, output):
    source,output = Path(source),Path(output)
    meta_path=Path(str(output)+'.meta.json')
    if output.exists() or meta_path.exists():
        raise ValueError("Choose new checkpoint and metadata paths.")
    raw=torch.load(source,map_location='cpu',weights_only=True)
    config=raw['config']
    for key,expected in MODEL_CONFIG.items():
        actual=raw.get(key,config.get(key))
        if actual != expected:
            raise ValueError('Not the public pure-vector contract: '+key)
    if config.get('disable_maxpool_state',False) or config.get('pos_weight') != 1.0:
        raise ValueError('Only the locked full-state, unweighted-MSE models are supported.')
    model=NeuralCAES()
    state=raw['state_dict']
    required=set(model.state_dict())
    allowed=required | {'question_weights.0.weight','question_weights.0.bias'}
    if not required <= set(state) <= allowed:
        raise ValueError('Unexpected research model tensors.')
    model.load_state_dict({key:state[key] for key in required},strict=True)
    training={key:config[key] for key in ['seed','lr','weight_decay','batch_size','epochs','patience',
                  'train_questions','val_questions','train_ids','val_ids'] if key in config}
    training.update(oracle_update='sequential' if config.get('rescue_variant')=='G2-seq-orth' else 'round',
                    orth_lambda=float(config.get('orth_weight',0.)),pos_weight=1.,
                    encoder_frozen=True,state_detached=False,
                    selection_metric='val_mse',validation_oracle_update='round')
    metrics={'val_mse':float(raw['val_weighted_mse'])}
    save_checkpoint(output,model,epoch=raw['epoch'],training=training,metrics=metrics)
    loaded,_=load_checkpoint(output)
    if not all(torch.equal(loaded.state_dict()[key],state[key]) for key in required):
        raise RuntimeError('Coverage weights changed during conversion.')
    metadata={'format':'cebra_pure_vector_v1','model_sha256':sha256(output),
              'source_checkpoint_sha256':sha256(source),'model_config':MODEL_CONFIG,
              'epoch':int(raw['epoch']),'training':training,'metrics':metrics,
              'conversion':'coverage tensors copied elementwise; unused uniform-mode mapping omitted'}
    write_json(meta_path,metadata)
    return metadata


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    convert(a.source,a.output)
