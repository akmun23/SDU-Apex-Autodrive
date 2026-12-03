"""Private qualified one-shot build: never trust or merge a preexisting cache."""
from contextlib import ExitStack
import errno
import os
from pathlib import Path
import shutil

import pytest

import private_native_build as nb


def private_tree(root):
    root.mkdir(mode=0o700)
    repo=Path(nb.__file__).resolve().parents[1]
    for path in nb._INPUT:
        (root/path).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(repo/path,root/path)
    return root


def test_preexisting_is_not_inspected_or_modified(tmp_path,monkeypatch):
    root=tmp_path/'repo'; root.mkdir(mode=0o700)
    (root/'build_task').symlink_to(tmp_path/'missing')
    monkeypatch.setattr(nb,'_build_pair',lambda *a: pytest.fail('must not compile'))
    assert nb.prepare_private_native(root)['status']=='stock'
    assert (root/'build_task').is_symlink() and not (tmp_path/'missing').exists()


def test_only_owner_exclusive_root_and_exact_source_qualify(tmp_path,monkeypatch):
    root=private_tree(tmp_path/'repo')
    monkeypatch.setattr(nb,'_build_pair',lambda *a: pytest.fail('must not compile'))
    root.chmod(0o755)
    assert 'owner-only' in nb.prepare_private_native(root)['reason']
    root.chmod(0o700)
    (root/nb._KERNEL).write_bytes(b'changed source')
    assert nb.prepare_private_native(root)['status']=='stock'
    assert not (root/'build_task').exists()


def test_unsupported_toolchain_and_unpublished_candidate_fall_back(tmp_path,monkeypatch):
    root=private_tree(tmp_path/'repo')
    monkeypatch.setattr(nb.subprocess,'check_output',lambda *a,**kw:b'other')
    assert 'compiler' in nb.prepare_private_native(root)['reason']
    monkeypatch.setattr(nb,'_GXX',nb._sha(b'other'))
    def mismatch(*_):
        raise ValueError('ELF mismatch')
    monkeypatch.setattr(nb,'_build_pair',mismatch)
    assert 'ELF mismatch' in nb.prepare_private_native(root)['reason']
    assert not (root/'build_task').exists()


def test_conflicting_publication_aborts_and_preserves_winner(tmp_path,monkeypatch):
    root=private_tree(tmp_path/'repo')
    monkeypatch.setattr(nb.subprocess,'check_output',lambda *a,**kw:b'test')
    monkeypatch.setattr(nb,'_GXX',nb._sha(b'test'))
    def conflict(*_):
        destination=root/'build_task'; destination.mkdir()
        (destination/'original').write_text('keep')
        raise FileExistsError(errno.EEXIST,'somebody else built first')
    monkeypatch.setattr(nb,'_build_pair',conflict)
    with pytest.raises(RuntimeError,match='concurrent'):
        nb.prepare_private_native(root)
    assert (root/'build_task'/'original').read_text()=='keep'


@pytest.mark.skipif(not hasattr(os,'memfd_create'),reason='Linux sealed snapshot')
def test_compiler_inputs_cannot_change_and_destination_is_no_replace(tmp_path):
    with ExitStack() as stack:
        fd=nb._seal(stack,'test-input',b'fixed')
        with pytest.raises(OSError) as change:
            os.write(fd,b'x')
        assert change.value.errno==errno.EPERM
        with pytest.raises(OSError):
            os.ftruncate(fd,0)
        assert os.pread(fd,5,0)==b'fixed'
    tree=tmp_path/'source'; dest=tmp_path/'target'
    tree.mkdir(); (tree/'pair').write_text('two')
    dest.mkdir()
    with pytest.raises(FileExistsError):
        nb._install(tree,dest)
    assert list(dest.iterdir())==[] and (tree/'pair').exists()
    fresh=tmp_path/'new'
    nb._install(tree,fresh)
    assert (fresh/'pair').read_text()=='two' and not tree.exists()


def test_mismatched_imported_provider_rejects_an_otherwise_valid_root(tmp_path,monkeypatch):
    from types import SimpleNamespace
    root=private_tree(tmp_path/'repo')
    monkeypatch.setitem(nb.sys.modules,'command_ocp',SimpleNamespace(__file__=str(tmp_path/'other.py')))
    assert 'provider' in nb.prepare_private_native(root)['reason']
    assert not (root/'build_task').exists()


@pytest.mark.parametrize('option,status,expected',[([],None,['run']),
    (['--private-native-prebuild'],'stock',['prebuild','run']),
    (['--private-native-prebuild'],'conflict',['prebuild']),
    (['--private-native-prebuild','--describe'],None,[])])
def test_cli_optin_before_engine_and_conflict_is_a_hard_stop(tmp_path,monkeypatch,option,status,expected):
    import signal
    import track_optimizer as opt
    import sys
    calls=[]
    def build(_):
        calls.append('prebuild')
        if status=='conflict':
            raise RuntimeError('concurrent build root appeared; refusing to run')
        return dict(status=status)
    def run(**_):
        calls.append('run')
        return {'status':'prepared'}
    yaml=tmp_path/'map.yaml'; pgm=tmp_path/'map.pgm'
    yaml.write_text('image: map.pgm\nresolution: 0.05\norigin: [0,0,0]\n')
    monkeypatch.setattr(nb,'prepare_private_native',build)
    monkeypatch.setattr(opt,'run_track',run)
    monkeypatch.setattr(signal,'signal',lambda *a:None)
    monkeypatch.setattr(sys,'argv',['track_optimizer',str(yaml),'--output',str(tmp_path/'run'),*option])
    if status=='conflict':
        with pytest.raises(RuntimeError,match='concurrent'):opt.main()
    else:assert opt.main()==0
    assert calls==expected
