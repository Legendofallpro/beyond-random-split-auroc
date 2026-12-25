#!/usr/bin/env python3
"""Bounded accelerator correctness probe, not ML training or a detector benchmark."""
import argparse
import json
import platform
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('results/accelerator_probe.json'))
    a=p.parse_args()
    result={'python':platform.python_version(),'platform':platform.platform(),
            'scope':'128x128 float32 matrix multiplication correctness; no model or training',
            'torch_version':None,'mps_is_built':None,'mps_is_available':None,'cuda_is_available':None}
    try:
        import torch
        result.update(torch_version=torch.__version__,mps_is_built=torch.backends.mps.is_built(),
                      mps_is_available=torch.backends.mps.is_available(),cuda_is_available=torch.cuda.is_available())
        if result['mps_is_available']:
            x=torch.arange(128*128,dtype=torch.float32).reshape(128,128)/(128*128)
            cpu=x@x.T;device=x.to('mps');actual=(device@device.T).cpu();torch.mps.synchronize()
            result.update(device='mps',max_abs_error=float((cpu-actual).abs().max()),
                          correctness_pass=bool(torch.allclose(cpu,actual,rtol=1e-4,atol=1e-4)),
                          allocated_mps_bytes=torch.mps.current_allocated_memory())
        else:result['limitation']='MPS unavailable to this process; build support does not establish runtime access'
    except (ImportError,RuntimeError) as e:result.update(error_type=type(e).__name__,error=str(e))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
