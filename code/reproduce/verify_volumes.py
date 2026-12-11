"""Verify a local BraTS-GLI pilot slice of the collection and emit portable checksums.

Usage: python verify_volumes.py --data /path/to/selected/cases --out ./volume_checksums.csv
On a full data directory, pass --cases selected_cases.txt with one visit name per line.
"""
import argparse
import csv
import gzip
import hashlib
import re
import struct
from pathlib import Path

import numpy as np

TYPES = {2:'u1',4:'i2',8:'i4',16:'f4',64:'f8',256:'i1',512:'u2',768:'u4'}
MODALITIES = ('t1n','t1c','t2w','t2f','seg')


def read_record(file, case, kind):
    open_file = gzip.open if file.name.endswith('.gz') else open
    with open_file(file,'rb') as stream:
        hdr = stream.read(348)
        endian = '<' if struct.unpack_from('<i',hdr,0)[0]==348 else '>'
        if struct.unpack_from(endian+'i',hdr,0)[0]!=348 or hdr[344:348]!=b'n+1\0':
            raise ValueError('Invalid NIfTI-1 header: '+file.name)
        dims = struct.unpack_from(endian+'8h',hdr,40)
        if dims[0] != 3 or min(dims[1:4])<=0:
            raise ValueError('Expected a 3-D volume: '+file.name)
        shape = dims[1:4]
        dtype = np.dtype(endian+TYPES[struct.unpack_from(endian+'h',hdr,70)[0]])
        zooms = struct.unpack_from(endian+'8f',hdr,76)[1:4]
        offset = int(struct.unpack_from(endian+'f',hdr,108)[0]); stream.seek(offset)
        payload = stream.read(int(np.prod(shape))*dtype.itemsize)
        if len(payload)!=int(np.prod(shape))*dtype.itemsize:
            raise ValueError('Volume data incomplete: '+file.name)
        values = np.frombuffer(payload, dtype=dtype)
        if not np.isfinite(values).all():raise ValueError('Nonfinite voxels: '+file.name)
        if kind == 'seg':
            labels = np.unique(values)
            if not np.isin(labels, [0,1,2,3]).all():raise ValueError('Unexpected segmentation labels: '+file.name)
            label_set = ' '.join(str(int(v)) for v in labels)
        else:
            label_set = ''
    with file.open('rb') as raw: digest=hashlib.file_digest(raw,'sha256').hexdigest()
    return dict(visit=case,modality=kind,file_name=file.name,size_bytes=file.stat().st_size,sha256=digest,shape='x'.join(map(str,shape)),voxel_spacing_mm='x'.join(f'{z:g}' for z in zooms),dtype=dtype.name,mask_values=label_set)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cases',type=Path);a=p.parse_args()
    cases=sorted(a.cases.read_text().splitlines()) if a.cases else sorted(x.name for x in a.data.iterdir() if x.is_dir() and re.fullmatch(r'BraTS-GLI-\d{5}-\d{3}',x.name))
    if not cases or len(set(cases))!=len(cases):raise ValueError('No case selected or duplicate visit')
    rows=[]
    for case in cases:
        rec=[]
        for kind in MODALITIES:
            matches=list((a.data/case).glob(f'{case}-{kind}.nii'))+list((a.data/case).glob(f'{case}-{kind}.nii.gz'))
            if len(matches)!=1:raise ValueError(f'Expected one {kind} volume for {case}')
            rec.append(read_record(matches[0],case,kind))
        if len({(r['shape'],r['voxel_spacing_mm']) for r in rec})!=1:raise ValueError(f'Mismatched dimensions in {case}')
        rows.extend(rec)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    temp=a.out.with_suffix('.csv.tmp')
    with temp.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temp.replace(a.out)
    print(f'{len(cases)} visits, {len(rows)} NIfTI files checked')

if __name__=='__main__': main()
