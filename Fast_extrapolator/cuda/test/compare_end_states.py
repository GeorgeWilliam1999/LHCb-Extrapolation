import numpy as np, sys, glob, os
d=sys.argv[1]; ref=sys.argv[2] if len(sys.argv)>2 else 'cpu'; oth=sys.argv[3] if len(sys.argv)>3 else 'host'
print(f"{'label':22s} {'max dxy um':>11s} {'p99 dxy um':>11s} {'max dslope':>11s} {'end median |dx| mm':>12s}")
for f in sorted(glob.glob(f'{d}/*.{oth}.f64')):
    lab=os.path.basename(f)[:-len(f'.{oth}.f64')]; g=f'{d}/{lab}.{ref}.f64'
    if not os.path.exists(g): print(lab,'no',ref); continue
    a=np.fromfile(f).reshape(-1,5); b=np.fromfile(g).reshape(-1,5)
    dxy=np.hypot(a[:,0]-b[:,0],a[:,1]-b[:,1])*1000; ds=np.abs(a[:,2:4]-b[:,2:4]).max()
    print(f"{lab:22s} {dxy.max():11.4g} {np.percentile(dxy,99):11.4g} {ds:11.3g} {np.median(np.abs(b[:,0])):12.4g}")
