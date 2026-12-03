import numpy as np, os, sys
rng=np.random.default_rng(1)
E=sys.argv[1]; os.makedirs(E,exist_ok=True)
def meta(folder, d):
    os.makedirs(folder,exist_ok=True)
    open(folder+'/meta','w').write(''.join(f'{k} {v}\n' for k,v in d.items()))
def f64(path,a): np.asarray(a,dtype=np.float64).tofile(path)
# map: 81 x 81 x 146, 100 mm, smooth dipole
nx,ny,nz=81,81,146; lo=(-4000.,-4000.,-500.)
x=lo[0]+100*np.arange(nx); y=lo[1]+100*np.arange(ny); z=lo[2]+100*np.arange(nz)
Z,Y,X=np.meshgrid(z,y,x,indexing='ij')
g=np.exp(-((Z-5000)/1800)**2)*np.exp(-(X/3000)**2-(Y/2500)**2)
By=-1.05*g*(1+0.1*np.sin(X/700)); Bx=0.05*g*np.sin(Y/900)*(X/2000); Bz=0.08*g*(Y/2000)*np.cos(Z/1300)
grid=np.concatenate([Bx.ravel(),By.ravel(),Bz.ravel()])
m=E+'/field_cubic'; meta(m,dict(name='cubic',nx=nx,ny=ny,nz=nz,inverse_cell_size_x=0.01,inverse_cell_size_y=0.01,inverse_cell_size_z=0.01,lowest_corner_x=lo[0],lowest_corner_y=lo[1],lowest_corner_z=lo[2],scale_to_tesla=1,has_cubic=1))
f64(m+'/grid.f64',grid); f64(m+'/cubic.f64',grid*1.01)
z0,z1=2648.2,7826.0
# Gauss-Legendre 2 stages
r3=np.sqrt(3)
nodes=[0.5-r3/6,0.5+r3/6]; weights=[0.5,0.5]; A=[0.25,0.25-r3/6,0.25+r3/6,0.25]
def layers(folder, sizes, d):
    for k,(o,i) in enumerate(zip(sizes[1:],sizes[:-1])):
        f64(f'{folder}/W{k}.f64', rng.normal(0,1/np.sqrt(i),(o,i))); f64(f'{folder}/b{k}.f64', rng.normal(0,0.1,o)); d[f'layer_{k}']=f'{o} {i}'
    d['layers']=len(sizes)-1
def chain(name, width, depth, steps, straight, per_track, summed, emitted):
    f=E+'/networks/'+name; os.makedirs(f,exist_ok=True); d=dict(kind='stage_network')
    layers(f,[6]+[width]*depth+[4*emitted],d)
    d.update(output_form='straight_line_plus_scaled_correction' if straight else 'direct_states', scale='per_track' if per_track else 'fixed',
             end_state='summed_from_the_stages' if summed else 'predicted', sweeps_inside=0, number_of_steps=steps, number_of_stages=2,
             states_emitted=emitted, first_plane_mm=z0, step_length_mm=(z1-z0)/steps, middle_of_start_planes_mm=(z0+z1)/2, half_range_of_start_planes_mm=(z1-z0)/2)
    meta(f,d); f64(f+'/scale_of_inputs.f64',[1000,1000,0.3,0.3,0.1])
    f64(f+'/scale_of_outputs.f64',[1e-2,1e-2,1e-5,1e-5] if straight else [1000,1000,0.3,0.3])
    f64(f+'/nodes.f64',nodes); f64(f+'/weights.f64',weights); f64(f+'/stage_matrix.f64',A)
chain('chain64',64,2,16,True,True,True,2)
chain('chain128g',128,2,8,True,False,True,3)
chain('chain32direct',32,2,8,False,False,False,3)
def corr(name, start, steps, kind, width=64, depth=2, degree=7):
    f=E+'/corrections/'+name; os.makedirs(f,exist_ok=True); d=dict(first_plane_mm=z0,last_plane_mm=z1,start=start,steps=steps,correction=kind)
    f64(f+'/scale_of_inputs.f64',[1000,1000,0.3,0.3,0.1])
    if kind=='network':
        layers(f,[5]+[width]*depth+[4],d); d.update(times_qop=1,scale_of_qop=0.1); f64(f+'/scale_of_outputs.f64',[5,5,1e-3,1e-3])
    else:
        d['degree']=degree
        from math import comb
        t=comb(degree+5,5); f64(f+'/coefficients.f64', rng.normal(0,1,4*t)*np.repeat([1,1,1e-4,1e-4],t)/np.sqrt(t))
    meta(f,d)
corr('line_2x64','straight_line',0,'network')
corr('line_3x64','straight_line',0,'network',64,3)
corr('line_2x128','straight_line',0,'network',128,2)
corr('nys12_2x64','nystrom',12,'network')
corr('nys4_poly7','nystrom',4,'polynomial',degree=7)
corr('line_poly9','straight_line',0,'polynomial',degree=9)
# allen utt
u=E+'/allen_utt'; os.makedirs(u,exist_ok=True)
hdr=[2665.,7826.,1500.,0.0,0.,0.,0.,0.3,0.25,1.,0.005,60,50,1,1,7,9,5,7]
tab=' '.join(str(v) for v in hdr)+'\n'
for ix in range(60):
    for iy in range(50):
        vals=np.concatenate([rng.normal(0,30,9)*0.5**np.arange(9), rng.normal(0,5,9)*0.5**np.arange(9), rng.normal(0,3,28)*0.1, rng.normal(0,1,7)*0.5**np.arange(7), rng.normal(0,1,7)*0.5**np.arange(7), rng.normal(0,1,20)*0.1])
        tab+=' '.join(f'{v:.6g}' for v in vals)+'\n'
open(u+'/params.tab','w').write(tab)
meta(u,dict(tab=u+'/params.tab')); f64(u+'/UTT_META.f64',hdr); f64(u+'/UTTF.f64',np.zeros(20))
# states
n=3000; p=rng.uniform(3,100,n); q=rng.choice([-1,1],n)
tx=rng.uniform(-0.25,0.25,n); ty=rng.uniform(-0.2,0.2,n)
st=np.stack([tx*z0+rng.normal(0,20,n), ty*z0+rng.normal(0,20,n), tx, ty, 0.299792458*q/p],1)
f64(E+'/states.f64',st)
print('ok')
