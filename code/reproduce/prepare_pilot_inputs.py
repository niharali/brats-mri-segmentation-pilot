"""Select the exact post-review pilot from a local or mounted Brats2023 source."""
from pathlib import Path
import argparse
import shutil
from tempfile import TemporaryDirectory

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path,required=True)
    p.add_argument('--dest', type=Path,required=True)
    p.add_argument('--copy',action='store_true')
    args=p.parse_args(); root=args.data.resolve(); dest=args.dest.resolve()
    cases=(Path(__file__).parent/'selected_cases.txt').read_text().splitlines()
    if not root.is_dir():p.error('Source directory not found')
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):p.error('Choose a new or empty destination')
    plan=[]
    for visit in cases:
        for modality in ('t1n','t1c','t2w','t2f','seg'):
            candidates=[f for suffix in ('nii','nii.gz') if (f:=root/visit/f'{visit}-{modality}.{suffix}').is_file()]
            if len(candidates)!=1 or candidates[0].stat().st_size==0:p.error(f'Missing, empty or ambiguous file for {visit} {modality}')
            plan.append((visit,candidates[0]))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.brats_stage_',dir=dest.parent) as tmp:
        staged=Path(tmp)/'pilot24';staged.mkdir()
        for visit,src in plan:
            day=staged/visit;day.mkdir(exist_ok=True);target=day/src.name
            if args.copy:shutil.copy2(src,target)
            else:target.symlink_to(src)
        if dest.exists():dest.rmdir()
        staged.rename(dest)
    print(f'{len(cases)} participants and {len(plan)} files prepared in {dest}')
if __name__=='__main__':main()
