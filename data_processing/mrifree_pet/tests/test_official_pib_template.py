from pathlib import Path
import hashlib,json
import pytest
from mrifree_pet.pipeline import read_config,check
from mrifree_pet.streaming import materialize_config
from mrifree_pet.images import PipelineError

ROOT=Path(__file__).resolve().parents[1]


def test_author_pib_asset_hash_and_default_without_experimental_opt_in(tmp_path):
 cfg=read_config(ROOT/'configs/pib_raw_native_regional.json')
 assert cfg['tracer']=='PIB' and not cfg.get('experimental_template')
 assert Path(cfg['template']).name=='Template_PIB_all.nii'
 record=json.loads(Path(cfg['template_source_record']).read_text())
 assert record['source_not_rpop'] is True
 assert hashlib.sha256(Path(cfg['template']).read_bytes()).hexdigest()==record['sha256']==cfg['template_sha256']
 path=materialize_config(cfg,tmp_path)
 result=check(path)
 assert result['regional']['available_regions']==161


def test_pib_pinned_hash_prevents_unintended_replacement(tmp_path):
 cfg=read_config(ROOT/'configs/pib_raw_native_regional.json');cfg['template_sha256']='0'*64
 p=tmp_path/'bad_hash.json';p.write_text(json.dumps(cfg))
 with pytest.raises(PipelineError,match='SHA-256'):check(p)


def test_explicit_template_override_removes_old_pinned_source(tmp_path):
 cfg=read_config(ROOT/'configs/pib_raw_native_regional.json')
 path=materialize_config(cfg,tmp_path,pib_template=cfg['template'])
 result=json.loads(path.read_text())
 assert 'template_sha256' not in result and 'template_source_record' not in result
 assert 'User-supplied PIB' in result['template_source']


def test_nav_candidate_still_requires_opt_in(tmp_path):
 cfg=read_config(ROOT/'configs/nav4694_raw_native_regional.json')
 with pytest.raises(PipelineError,match='unvalidated research candidate'):materialize_config(cfg,tmp_path)
