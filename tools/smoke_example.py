"""CPU-only synthetic execution example, NOT benchmark results or BGE quality."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import torch
import cebra
from cebra_data import load_rows, occurrences, question_text, subquery, write_json
from cebra_vectors import save_chunk_store, save_query_cache


def main(output):
    output=Path(output)
    cebra.new_output(output)
    output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    rows=[row for split in ['train','calibration','test']
          for row in load_rows(root/f'examples/smoke/{split}.jsonl')]
    if any(row.get('_cebra_example')!='synthetic-smoke' for row in rows):
        raise ValueError('Smoke utility accepts marked fictional fixtures only.')
    ids=list(dict.fromkeys(str(doc['id']) for row in rows for _,_,doc in occurrences(row)))
    texts=list(dict.fromkeys(text for row in rows for text in
                            [question_text(row),*[subquery(row,t) for t,_,_ in occurrences(row)]]))
    rng=np.random.default_rng(42)
    def vectors(n):
        x=rng.standard_normal((n,768)).astype(np.float32)
        return x/np.linalg.norm(x,axis=1,keepdims=True)
    save_chunk_store(output/'vectors',ids,vectors(len(ids)),dataset='synthetic',synthetic=True)
    save_query_cache(output/'queries',texts,vectors(len(texts)),synthetic=True)
    common=['--vectors',str(output/'vectors'),'--query-cache',str(output/'queries')]
    torch.set_num_threads(2)
    cebra.main(['train','--fpath',str(root/'examples/smoke/train.jsonl'),
                '--output',str(output/'training'),'--epochs','2',*common])
    model=['--model',str(output/'training/best.pt')]
    cebra.main(['calibrate','--fpath',str(root/'examples/smoke/calibration.jsonl'),
                '--split-manifest',str(root/'examples/smoke/calibration.manifest.json'),
                '--output',str(output/'calibration.json'),*model,*common])
    cebra.main(['retain','--fpath',str(root/'examples/smoke/test.jsonl'),
                '--lock',str(output/'calibration.json'),'--output',str(output/'retained.jsonl'),*model,*common])
    cebra.main(['evaluate','--fpath',str(output/'retained.jsonl'),'--output',str(output/'metrics_smoke.json')])
    write_json(output/'PURPOSE.json',{'synthetic_vectors':True,'benchmark_result':False,
                                    'purpose':'Fictional rows and random normalized vectors for CPU execution only.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
