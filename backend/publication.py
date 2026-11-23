"""Same-volume, no-replace publication. Never edits the old generation."""
import ctypes
import os
from pathlib import Path
import sys

def publish_new(source,destination):
    source,destination=Path(source).resolve(),Path(destination).absolute()
    if source.parent!=destination.parent:
        # Importers stage below a private sibling container on the same volume.
        if source.anchor!=destination.anchor:raise ValueError('Publication requires the same volume')
    if os.name=='nt':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        move=kernel.MoveFileExW;move.argtypes=[ctypes.c_wchar_p,ctypes.c_wchar_p,ctypes.c_uint];move.restype=ctypes.c_int
        if not move(str(source),str(destination),8):raise ctypes.WinError(ctypes.get_last_error())
    elif sys.platform.startswith('linux'):
        libc=ctypes.CDLL(None,use_errno=True)
        try:rename=libc.renameat2
        except AttributeError:raise OSError('Atomic no-replace rename unavailable')
        rename.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint];rename.restype=ctypes.c_int
        if rename(-100,os.fsencode(source),-100,os.fsencode(destination),1):raise OSError(ctypes.get_errno(),'Atomic no-replace publication failed')
    else:raise OSError('Atomic no-replace publication unsupported on this platform')
    sync_directory(destination.parent)

def sync_directory(directory):
    if os.name=='nt':return False
    fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return True

def flush_generation(folder):
    root=Path(folder).resolve();files=[]
    for p in root.rglob('*'):
        if p.is_symlink() or not p.resolve().is_relative_to(root):raise ValueError('Linked generation component rejected')
        if p.is_file():files.append(p)
    if len(files)>64:raise ValueError('Too many generation components')
    # Outer manifest is flushed last, after every referenced payload.
    files.sort(key=lambda p:p.name=='manifest.json')
    for p in files:
        with p.open('r+b') as stream:stream.flush();os.fsync(stream.fileno())
    for p in sorted((p for p in root.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):sync_directory(p)
    sync_directory(root)
    return {'files_flushed':len(files),'directory_fsync':os.name!='nt','power_loss_durability_proven':False}
