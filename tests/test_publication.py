import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
CORE_HASHES={
 'src/evaluation/cmrg_calibrated.py':'f2aea1e721145bd9288f3637a21b537af6dfbb5d9619d120c34cc60589ab5bf2',
 'src/evaluation/run_four_configs.py':'6f54083a203a52a2b5f19ea5f7a4102399173d6d9ebc21bbb0066e92fa395fe7',
 'src/evaluation/cmrg_controls.py':'9230b51b2093cb4adab3f893a3a2ab6511c2c8728337c63ae3867acffabdb281',
 'src/evaluation/cmrg_retrieve_metrics.py':'f6b4b780ee58f9d4dfda13f6b37a59976b2e75e862670efd97f95572d14c5aab',
}


def exporter():
    spec=importlib.util.spec_from_file_location('anonymous_export',ROOT/'tools/export_anonymous.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_historical_core_files_unchanged():
    for name,expected in CORE_HASHES.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected


def test_readme_current_model_and_policy():
    text=(ROOT/'README.md').read_text()
    assert text.startswith('# CEBRA\n')
    assert 'State-Aware Chunk Reduction for Efficient Context Construction in Multi-Hop RAG' in text
    for expected in ['synthetic smoke example','Built with Meta Llama 3.','5382','384','2,214,912',
                     'F_strict','F_recall','orthogonality `λ=0.002`','assets/cebra-neural.svg']:
        assert expected in text
    assert 'class-balanced logistic-regression scorer' not in text
    assert 'github.com/' not in text.split('## Quick start')[1].split('## Paper architecture')[0]
    assert not (ROOT/'FULL_WORKSPACE_SNAPSHOT.md').exists()


def test_original_nonpublic_framework_asset_not_overwritten():
    path=ROOT/'assets/framework-1.pdf'
    if path.exists():  # intentionally absent in the anonymous export
        assert hashlib.sha256(path.read_bytes()).hexdigest()=='63be630f0a06c0df7f145570d579e7fb0577cf2ec14b121e5f337a944e0ad5cc'
    import xml.etree.ElementTree as ET
    svg=ET.parse(ROOT/'assets/cebra-neural.svg').getroot()
    assert svg.attrib['viewBox']=='0 0 1240 460'


def test_local_markdown_links_exist():
    for path in [ROOT/'README.md',*list((ROOT/'docs').glob('*.md'))]:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if not target.startswith(('https://','http://','#','mailto:')):
                assert (path.parent/target.split('#')[0]).exists(),(path,target)


def test_public_model_metadata_and_code_not_ignored():
    if not (ROOT/'.git').exists():return
    names=[str(p.relative_to(ROOT)) for p in exporter().public_files()]
    result=subprocess.run(['git','check-ignore',*names],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==1,result.stdout


def test_third_party_license_preserved():
    assert 'Copyright (c) Microsoft Corporation.' in (ROOT/'LICENSE').read_text()
    assert 'permission notice shall be included' in (ROOT/'LICENSE').read_text()
    assert 'Meta Llama 3' in (ROOT/'NOTICE').read_text()
    assert 'NIL-zhuang/EfficientRAG-official' in (ROOT/'docs/third-party.md').read_text()


def test_public_text_and_checkpoint_metadata_private_patterns():
    ex=exporter()
    hits=[hit for path in ex.public_files() for hit in ex.scan_file(path,path.relative_to(ROOT).as_posix())]
    assert not hits,hits


def test_synthetic_split_disjointness_and_manifest_unchanged():
    ids={split:[json.loads(l)['id'] for l in (ROOT/f'examples/smoke/{split}.jsonl').read_text().splitlines()] for split in ['train','calibration','test']}
    assert not set(ids['train'])&set(ids['calibration'])
    assert not set(ids['train'])&set(ids['test'])
    assert not set(ids['calibration'])&set(ids['test'])
    m=json.loads((ROOT/'examples/smoke/calibration.manifest.json').read_text())
    assert m['question_ids']==ids['calibration']
    assert m['sha256']==hashlib.sha256((ROOT/'examples/smoke/calibration.jsonl').read_bytes()).hexdigest()


def test_export_excludes_history_caches_old_models_and_private_outputs(tmp_path):
    ex=exporter();path=tmp_path/'anonymous.zip'
    result=ex.export(path)
    assert result['generic_private_text_hits']==0
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist())==result['files']
        for name in z.namelist():
            assert not any(part in name.split('/') for part in ['.git','.venv','__pycache__','outputs','refine-logs','implement-stage'])
            assert not name.endswith('.pkl') and 'framework-1' not in name
        assert 'CEBRA/models/caes-2wiki-trajectory.pt' in z.namelist()
        assert 'CEBRA/models/caes-hotpotqa-trajectory.pt' in z.namelist()
        assert all(i.date_time==(2026,1,1,0,0,0) for i in z.infolist())
