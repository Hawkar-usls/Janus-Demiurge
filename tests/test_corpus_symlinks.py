import json
from janus_model.corpus import iter_source_files

def test_iter_source_files_skips_symlinked_file(tmp_path):
    registry = tmp_path / "registry"
    manifest = registry / "EYE" / "training" / "EYE-META-REGISTRY-TRAINING-MANIFEST-v1.0.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"corpus_contract": {}}), encoding="utf-8")
    good = registry / "good.md"
    good.write_text("in registry", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("outside", encoding="utf-8")
    link = registry / "linked.md"
    link.symlink_to(outside)
    sources = set(iter_source_files(registry))
    assert good in sources
    assert link not in sources
    
