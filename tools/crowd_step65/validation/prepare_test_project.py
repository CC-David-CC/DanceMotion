"""Assemble isolated local integration inputs from actual recovered artifacts.

Never invent a native .blend file or native receipt. No source project is mutated.
"""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
DEST=WORK/'step65_test_project'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def skip(relative):
    return '__pycache__' in relative.parts or relative.suffix in ('.pyc','.blend') or relative.name=='return_manifest.json'


def main():
    if DEST.exists():
        raise RuntimeError('Refusing to overwrite an existing isolated test project')
    DEST.mkdir()
    provenance={}
    equal_duplicates=[]
    excluded=[]

    def put(raw,rel,origin,mode=None):
        relative=PurePosixPath(rel)
        if relative.is_absolute() or '..' in relative.parts or '\\' in rel or not relative.parts:
            raise ValueError('Unsafe copied path')
        if skip(relative):
            excluded.append({'path':rel,'origin':origin})
            return
        target=DEST.joinpath(*relative.parts)
        digest=hashlib.sha256(raw).hexdigest()
        if target.exists():
            if sha(target)!=digest:
                raise ValueError('Conflicting actual source bytes: '+rel)
            equal_duplicates.append({'path':rel,'additional_origin':origin})
            return
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(raw)
        if mode is not None: target.chmod(mode & 0o777)
        provenance[rel]={'sha256':digest,'size_bytes':len(raw),'origin':origin}

    def tree(folder,prefix=''):
        for source in sorted(folder.rglob('*')):
            if source.is_symlink(): raise ValueError('Unexpected source symlink: '+str(source))
            if not source.is_file(): continue
            rel=(PurePosixPath(prefix)/source.relative_to(folder).as_posix()).as_posix()
            put(source.read_bytes(),rel,str(source.relative_to(WORK)),stat.S_IMODE(source.stat().st_mode))

    tree(WORK/'reference_project')
    archive=WORK/'recovered/step52_ten_smoke_return.zip'
    with zipfile.ZipFile(archive) as z:
        seen=set()
        for entry in z.infolist():
            if entry.is_dir():continue
            if entry.filename in seen:raise ValueError('Duplicate archive path')
            seen.add(entry.filename)
            if stat.S_ISLNK(entry.external_attr>>16):raise ValueError('Archive symlink')
            put(z.read(entry),entry.filename,archive.relative_to(WORK).as_posix()+':'+entry.filename)
    tree(WORK/'step64_return')
    tree(WORK/'step65_recovered/step56','tools/observations_step56')
    tree(WORK/'step62_source','tools/framing_step62')
    checkpoint64=json.loads((WORK/'step64_return/tools/attribution_step64/checkpoint.json').read_text())
    checkpoint62=json.loads((WORK/'step62_source/checkpoint.json').read_text())
    checks=[]
    for label,files in [('step64',checkpoint64['files']),('step62_step56',{
            k:v for k,v in checkpoint62['files'].items() if k.startswith('tools/observations_step56/')} )]:
        for rel,expected in sorted(files.items()):
            target=DEST/rel
            actual=sha(target) if target.is_file() else None
            checks.append({'checkpoint':label,'path':rel,'expected_sha256':expected,'actual_sha256':actual,
                           'status':'MISSING' if actual is None else 'MATCH' if actual==expected else 'MISMATCH'})
    summary={'schema':'dancemotion.step65.isolated_validation_inputs.v1',
             'test_project':str(DEST),'native_blend_files_present':list(str(p.relative_to(DEST)) for p in DEST.rglob('*.blend')),
             'native_receipts_are_copies_of_actual_returns':True,
             'files':provenance,'identical_duplicate_sources':equal_duplicates,'excluded':excluded,
             'checkpoint_checks':checks,
             'checkpoint_status_counts':dict(Counter(x['status'] for x in checks)),
             'expected_unavailable_native_scene':{
                 'path':'scenes/physics_step52_ten_inspection.blend',
                 'sha256':'74c9f88a0e043b832905724c1574485f7055434da1c25bd26b69d28333a2ca9c',
                 'status':'NOT_IN_RETURN_ARCHIVE_NO_PLACEHOLDER_CREATED'}}
    (HERE/'test_project_inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('files','identical_duplicate_sources','excluded','checkpoint_checks')},indent=2))
    print('FILE_COUNT',len(provenance),'IDENTICAL_DUPLICATES',len(equal_duplicates))
    print('NONMATCH_CHECKS',json.dumps([r for r in checks if r['status']!='MATCH'],indent=2))


if __name__=='__main__':main()
