"""One-shot compile for an exclusively owned NEW build root.

Opt in on a private immutable working tree. This host qualification pins two
complete legacy ELF binaries, not just exported symbols. Nothing here loads a
library, certifies a trajectory, or selects a cached trajectory. The normal
compiler/validator is unchanged on unsupported machines or warm installations.
"""
from __future__ import annotations

import ctypes as C
from contextlib import ExitStack
import errno
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
import tempfile

_PLANT = 'f1tenth_mpc/'
_KERNEL = 'raceline_optimizer/command_ocp_kernel.cpp'
# Order is the date-independent stock command/source digest input order.
_INPUT = {
    _PLANT+'src/unity_source_plant.cpp': 'bac038b6a02122a5979db28b56c4bf9804086fcca02ae5fc3f0049f26348a7a8',
    _PLANT+'src/unity_source_plant_c.cpp': 'aff08f21a3ea39df6ff042c0c890f5b073353eff492ff702baa85513b6ab1406',
    _PLANT+'include/unity_source_plant.hpp': '458d9088c89699014a0856e34309a2c56fc72990978588ea0731af0f82ed14af',
    _PLANT+'include/unity_source_plant_c.h': '148d9a2d9b5ac7a86ad3fe96afc9cab840879e0fb6efc81a2831af7a9015003a',
    _KERNEL: '4088b564e9864ec7a8d4f2a4272042f761a789c05e23e853ff288427cf965424',
}
_LOADERS = {'command_ocp.py':'8fea3a332f2280fcf11deb8322d40c3a424f5745db15c453c27a9ac68c05501c',
            'plant_library.py':'f379fd0c7ffa9719c371432962842da13b2e51b5bc5a87ae468139e7fabe59de'}
_ELF = ('441ab3fd39081cea0d403d5ea077312aecd94cd397e4bd764629214259c05424',
        '85c71d2dddd40a7a24670fe17a3159f00fc2216672f9af169dadadb420755c21')
_GXX = '5f6798e87440f1e8b88bf6822c33bebe434f83374640a7f8ba967902ee1ea098'
_FLAGS = ('g++','-std=c++17','-O3','-DNDEBUG','-ffp-contract=off','-fPIC')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _seal(stack, label, data):
    fd = os.memfd_create(label, os.MFD_ALLOW_SEALING)
    stack.callback(os.close, fd)
    with os.fdopen(os.dup(fd),'wb') as out:
        out.write(data)
    os.lseek(fd,0,os.SEEK_SET)
    # Linux F_ADD_SEALS/F_GET_SEALS and F_SEAL_{SEAL,SHRINK,GROW,WRITE}.
    fcntl.fcntl(fd,1033,15)
    if fcntl.fcntl(fd,1034) != 15:
        raise RuntimeError('immutable compiler snapshot unavailable')
    return fd


def _fd(fd):
    return f'/proc/self/fd/{fd}'


def _install(tree, dest):
    libc = C.CDLL(None,use_errno=True)
    if not hasattr(libc,'renameat2'):
        raise OSError(errno.ENOSYS,'atomic new-root install unavailable')
    rc = libc.renameat2(-100,os.fsencode(tree),-100,os.fsencode(dest),1)
    if rc:
        code = C.get_errno()
        raise OSError(code,os.strerror(code),str(dest))


def _build_pair(root, sources, version):
    cmd_key = hashlib.sha256(version+b'-O3 -ffp-contract=off')
    replay_key = hashlib.sha256()
    for path, data in sources.items():
        cmd_key.update(data)
        if path != _KERNEL:
            replay_key.update(os.fsencode(str(root/path))); replay_key.update(data)
    labels = ('command_ocp/command_ocp_'+cmd_key.hexdigest()[:20]+'.so',
              'source_witness/lib_apex_source_'+replay_key.hexdigest()[:16]+'.so')
    def line(path):
        return b'#line 1 "'+os.fsencode(root/path)+b'"\n'
    with ExitStack() as stack:
        wd = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.paired-plant-',dir=root)))
        tree = wd/'build_task'
        headers = {}
        for path, data in sources.items():
            if path.endswith(('.hpp','.h')):
                headers[Path(path).name] = _seal(stack,Path(path).name,line(path)+data)
        objects = []
        for path, data in sources.items():
            if not path.endswith('.cpp'):
                continue
            def replace_inc(match):
                return match[1]+b'"'+_fd(headers[match[2].decode()]).encode()+b'"'
            data = re.sub(rb'^([ \t]*#[ \t]*include[ \t]+)"([^"]+)"',replace_inc,data,flags=re.M)
            name = Path(path).name
            fd = _seal(stack,name,line(path)+data)
            assembly = subprocess.check_output([*_FLAGS,'-x','c++','-S',_fd(fd),'-o','-'],
                                                pass_fds=(fd,*headers.values()))
            tag, sep, body = assembly.partition(b'\n')
            if not sep or tag != b'\t.file\t"'+str(fd).encode()+b'"':
                raise ValueError('assembler source identity does not match qualified toolchain')
            assembly = b'\t.file\t"'+name.encode()+b'"\n'+body
            af = _seal(stack,name+'.s',assembly)
            obj = wd/(name+'.o')
            subprocess.run([*_FLAGS,'-x','assembler','-c',_fd(af),'-o',str(obj)],
                           pass_fds=(af,),check=True)
            objects.append(_seal(stack,obj.name,obj.read_bytes()))
        for label, inputs, pin in zip(labels,(objects,objects[:2]),_ELF):
            target = tree/label
            target.parent.mkdir(parents=True)
            subprocess.run([*_FLAGS,'-shared',*map(_fd,inputs),'-o',str(target)],
                           pass_fds=tuple(inputs),check=True)
            if _sha(target.read_bytes()) != pin:
                raise ValueError('qualified legacy ELF mismatch: '+Path(label).name)
        _install(tree,root/'build_task')
    return dict(status='installed', command_sha256=_ELF[0], replay_sha256=_ELF[1])


def prepare_private_native(repo):
    """Optional fresh local bootstrap. A caller owns the root and must exclude other writers.

    'stock' opts out without publishing anything. Existing caches are *not*
    attested or changed. Publication conflict is a hard error, never a cache hit.
    """
    def stock(reason):
        return dict(status='stock',reason=reason)
    root = Path(repo).resolve(strict=True)
    if os.path.lexists(root/'build_task'):
        return stock('existing build root left untouched')
    st = root.stat()
    if (st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) != 0o700):
        return stock('new checkout must be private and owner-only (0700)')
    try:
        # Legacy source_hash() UTF-8-encodes the source path, and #line must
        # not see characters with special meaning in C string tokens.
        name = str(root).encode('ascii')
    except UnicodeEncodeError:
        return stock('unqualified checkout path encoding')
    if not re.fullmatch(rb'[A-Za-z0-9_/. +\-]+',name):
        return stock('unqualified checkout path characters')
    if (sys.platform != 'linux' or platform.machine() != 'x86_64'
            or not hasattr(os,'memfd_create') or not Path('/proc/self/fd').is_dir()):
        return stock('unqualified platform')
    here = Path(__file__).resolve().parent
    try:
        inputs = {path:(root/path).read_bytes() for path in _INPUT}
        # A managed private source-only root can differ from this Python
        # installation. Check the actual already-loaded providers, if present,
        # not unrelated copied .py files in the C++ build root.
        for filename in _LOADERS:
            loaded = sys.modules.get(Path(filename).stem)
            if loaded is not None and Path(getattr(loaded,'__file__','') or '.').resolve() != here/filename:
                return stock('unqualified loaded Python provider')
        if (any(_sha(raw) != _INPUT[path] for path, raw in inputs.items())
                or _sha((here/Path(_KERNEL).name).read_bytes()) != _INPUT[_KERNEL]
                or any(_sha((here/path).read_bytes()) != pin for path,pin in _LOADERS.items())):
            return stock('unqualified source or loader')
        version = subprocess.check_output(['g++','--version'])
        if _sha(version) != _GXX:
            return stock('unqualified compiler version')
        return _build_pair(root,inputs,version)
    except FileExistsError:
        raise RuntimeError('concurrent build root appeared; refusing to run') from None
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        # No mismatch may publish or load a speculative pair. Fall back only
        # with an absent destination; ordinary code compiles from source.
        if os.path.lexists(root/'build_task'):
            raise RuntimeError('concurrent build root appeared; refusing to run') from exc
        return stock('private candidate not installed: '+str(exc))
