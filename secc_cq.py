#!/usr/bin/env python3
"""SECC reduced FRW with stationary AdS5 DtN, backward-Euler CQ.
Not an exact moving-brane/Einstein-bulk solver; not a DESI likelihood.
Units: H_ref=1, kappa4^2/3=1; scalar amplitudes use canonical brane units.
Phi=q/sqrt(2), fixed phase, zero gauge field; no spatial vortex dynamics.
Potential: V = m_q^2 q^2/2 + lambda q^4/4 + M2 psi^2/2 + g psi q^2/2.
The canonical q convention explicitly defines the portal normalization here.
Outputs: trajectories, convergence diagnostics, metadata, figures.
Requires numpy, scipy, matplotlib. Run: python secc_cq.py --steps 400
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.special import kve
from scipy.optimize import root
from scipy.integrate import cumulative_trapezoid

@dataclass(frozen=True)
class Params:
    L: float = 0.001
    m5: float = 0.0
    M2: float = 2.0
    g: float = 0.4
    mq2: float = -1.0
    lam: float = 1.0
    matter_ref: float = 0.30
    radiation_ref: float = 9e-5
    vacuum: float = 0.70
    a_init: float = 0.5
    q_init: float = 0.01
    u_init: float = 0.0
    W_init: float = 0.0
    duration: float = 0.85
    max_HL: float = 0.1

    @property
    def nu(self): return float(np.sqrt(4 + (self.m5*self.L)**2))
    @property
    def sigma(self): return 2/self.L**2
    @property
    def k5sq(self): return 3*self.L

def validate(p):
    if min(p.L,p.M2,p.lam,p.a_init,p.duration) <= 0:
        raise ValueError('L, M2, lambda, a_init, duration must be positive')
    if p.lam-p.g**2/(2*p.M2) <= 0:
        raise ValueError('Potential not strictly bounded after eliminating psi')

def sigma_laplace(s,p):
    """Two-sided DtN, Re(s)>0; retarded continuation s=0+-i omega."""
    s=np.asarray(s,dtype=complex)
    x=s*p.L
    if np.any(np.real(s)<=0):
        raise ValueError('Laplace samples must have Re(s)>0')
    return 2/p.L*(2-p.nu-x*kve(p.nu-1,x)/kve(p.nu,x))

def cq_weights(h,n,p):
    """BE-CQ: Sigma((1-zeta)/h)=sum_j weights[j] zeta**j."""
    nfft=1 << int(np.ceil(np.log2(8*(n+1))))
    radius=np.exp(np.log(1e-12)/nfft)
    zeta=radius*np.exp(-2j*np.pi*np.arange(nfft)/nfft)
    vals=sigma_laplace((1-zeta)/h,p)
    coeff=np.fft.ifft(vals)[:n+1]/radius**np.arange(n+1)
    leakage=np.max(np.abs(coeff.imag))/max(1.,np.max(np.abs(coeff.real)))
    if not np.all(np.isfinite(coeff)) or leakage>1e-7:
        raise RuntimeError('CQ weight construction failed reality/finite check')
    return coeff.real

def potential(q,psi,p):
    return .5*p.mq2*q*q+.25*p.lam*q**4+.5*p.M2*psi*psi+.5*p.g*psi*q*q

def background(a,q,u,psi,W,p):
    if a<=0: raise ValueError('Nonpositive scale factor')
    rm=p.matter_ref/a**3
    rr=p.radiation_ref/a**4
    rho=rm+rr+p.vacuum+.5*u*u+potential(q,psi,p)
    pressure=rr/3-p.vacuum+.5*u*u-potential(q,psi,p)
    h2=rho+rho*rho/(2*p.sigma)+W
    if h2<=0: raise ValueError('Nonpositive Friedmann RHS; no clipping allowed')
    return np.sqrt(h2),rho,pressure

def simulate(p,n):
    validate(p)
    dt=p.duration/n
    weights=cq_weights(dt,n,p)
    sig0=2/p.L*(2-p.nu)
    psi0=-(.5*p.g*p.q_init**2)/(p.M2-sig0)
    # Static prehistory, perturbed causally after t=0.
    a=np.empty(n+1); q=a.copy(); u=a.copy(); psi=a.copy(); W=a.copy()
    H=a.copy(); rho=a.copy(); pressure=a.copy(); Q=np.zeros(n+1); Pn=a.copy()
    j=a.copy(); trace_res=np.zeros(n+1); solver_res=np.zeros(n+1)
    a[0],q[0],u[0],psi[0],W[0]=p.a_init,p.q_init,p.u_init,psi0,p.W_init
    H[0],rho[0],pressure[0]=background(a[0],q[0],u[0],psi0,W[0],p)
    if H[0]*p.L>p.max_HL:
        raise RuntimeError('Initial HL exceeds configured stationary-kernel validity screen')
    j[0]=p.M2*psi0+.5*p.g*q[0]**2
    Pn[0]=j[0]**2/8-.5*p.m5**2*psi0**2
    A=p.k5sq**2/18
    B=2*p.k5sq/3
    for k in range(1,n+1):
        history=sig0*psi0+np.dot(weights[1:k+1],psi[k-1::-1]-psi0)
        def unpack(x):
            an,qn,un,wn=x
            sn=(history-weights[0]*psi0-.5*p.g*qn**2)/(p.M2-weights[0])
            hn,rn,pn=background(an,qn,un,sn,wn,p)
            ds=(sn-psi[k-1])/dt
            jn=p.M2*sn+.5*p.g*qn**2
            flux=jn*ds
            normal=.5*ds**2+jn**2/8-.5*p.m5**2*sn**2
            return sn,hn,rn,pn,flux,normal,jn
        def residual(x):
            try:
                sn,hn,rn,pn,flux,normal,jn=unpack(x)
                an,qn,un,wn=x
                force=(p.mq2+p.g*sn)*qn+p.lam*qn**3
                return np.array([
                    an-a[k-1]-dt*an*hn,
                    qn-q[k-1]-dt*un,
                    un-u[k-1]+dt*(3*hn*un+force),
                    wn-W[k-1]+dt*(4*hn*wn+A*(p.sigma+rn)*flux+B*hn*normal)
                ])
            except (ValueError,FloatingPointError):
                return np.full(4,1e20)
        guess=np.array([a[k-1]*(1+dt*H[k-1]),q[k-1]+dt*u[k-1],u[k-1],W[k-1]])
        fit=root(residual,guess,tol=1e-10)
        err=float(np.max(np.abs(residual(fit.x))))
        if not np.isfinite(err) or err>1e-8:
            raise RuntimeError(f'Implicit solve failed at step {k}: {fit.message}, residual={err}')
        a[k],q[k],u[k],W[k]=fit.x
        psi[k],H[k],rho[k],pressure[k],Q[k],Pn[k],j[k]=unpack(fit.x)
        trace_res[k]=j[k]-(weights[0]*(psi[k]-psi0)+history)
        solver_res[k]=err
        if H[k]*p.L>p.max_HL:
            raise RuntimeError('HL exceeds configured stationary-kernel validity screen')
    t=np.arange(n+1)*dt
    ds=np.r_[0,np.diff(psi)/dt]
    ward=np.diff(rho)/dt+3*H[1:]*(rho[1:]+pressure[1:])-Q[1:]
    ward_scale=1+np.abs(Q[1:])+np.abs(3*H[1:]*(rho[1:]+pressure[1:]))
    # Independent first-order Raychaudhuri check inferred from the stated balances.
    dh_expected=-(1+rho/p.sigma)*(rho+pressure)*1.5-2*W-p.k5sq*Pn/3
    ray=np.diff(H)/dt-dh_expected[1:]
    diag=dict(steps=n,dt=dt,max_HL=float(np.max(H*p.L)),
        max_trace_residual=float(np.max(np.abs(trace_res))),
        max_nonlinear_residual=float(np.max(solver_res)),
        max_scaled_ward_residual=float(np.max(np.abs(ward/ward_scale))),
        max_raychaudhuri_residual=float(np.max(np.abs(ray))),
        final_a=float(a[-1]),static_kernel_FRW_is_approximate=True)
    return dict(t=t,a=a,q=q,u=u,psi=psi,W=W,H=H,rho=rho,p=pressure,Q=Q,Pn=Pn,j=j,psidot=ds),diag

def save_results(data,p,dest):
    names=list(data)
    np.savetxt(dest/'trajectory.csv',np.column_stack([data[k] for k in names]),delimiter=',',header=','.join(names),comments='')
    a=data['a']; H=data['H']; q=data['q']; u=data['u']
    vacuum_de=p.vacuum+.5*u*u+potential(q,data['psi'],p)+data['rho']**2/(2*p.sigma)+data['W']
    dW=-4*H*data['W']-p.k5sq**2/18*(p.sigma+data['rho'])*data['Q']-2*p.k5sq/3*H*data['Pn']
    drho=-3*H*(data['rho']+data['p'])+data['Q']
    dde=-3*H*u*u+data['Q']+(data['rho']/p.sigma)*drho+dW
    weff=np.full_like(H,np.nan)
    mask=vacuum_de>0
    weff[mask]=-1-dde[mask]/(3*H[mask]*vacuum_de[mask])
    # Observational convention a(today)=1; normalize H by H(today), not H_ref.
    if a[0]>1 or a[-1]<1:
        raise RuntimeError('Trajectory must bracket a=1 to define present observables')
    present=float(np.interp(1.,a,H))
    take=a<=1
    av=np.r_[a[take],1.]; hv=np.r_[H[take],present]
    integral=cumulative_trapezoid(1/(av*av*hv),av,initial=0)
    z=1/av-1
    dm=(integral[-1]-integral)*present
    dh=present/hv
    np.savetxt(dest/'distances_dimensionless.csv',np.column_stack([z,hv/present,dm,dh]),delimiter=',',header='z,E_today,Htoday_DM_over_c,Htoday_DH_over_c',comments='')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    zz=1/a-1
    ax[0,0].plot(zz,weff); ax[0,0].axhline(-1,color='k',ls='--'); ax[0,0].set_ylabel('w_DE, effective reconstruction')
    ax[0,1].plot(zz,data['psi'],label='brane trace psi'); ax[0,1].plot(zz,q,label='canonical q'); ax[0,1].legend()
    ax[1,0].plot(z,dm,label='H(today) D_M / c'); ax[1,0].legend()
    ax[1,1].plot(z,dh,label='H(today) D_H / c'); ax[1,1].legend()
    for axis in ax.flat:
        axis.set_xlim(0,1/p.a_init-1); axis.set_xlabel('z'); axis.grid(alpha=.3)
    fig.suptitle('Reduced SECC + stationary AdS DtN (CQ); no DESI fit, no vortex claim')
    fig.tight_layout(); fig.savefig(dest/'diagnostic.png',dpi=150); plt.close(fig)
    return dict(H_today_over_Href=present,q_normalization='Phi=q/sqrt(2), fixed phase',
        BAO_note='D_M/r_d needs c/(H_today*r_d); no r_d prediction or DESI data supplied')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=400)
    parser.add_argument('--out',type=Path,default=Path('secc_results'))
    args=parser.parse_args()
    if args.steps<40: parser.error('Use at least 40 steps')
    args.out.mkdir(parents=True,exist_ok=True)
    p=Params()
    coarse,dc=simulate(p,args.steps)
    fine,df=simulate(p,2*args.steps)
    finer,dff=simulate(p,4*args.steps)
    convergence={}
    for key in ['a','q','psi','W','H']:
        e1=float(np.max(np.abs(coarse[key]-fine[key][::2])))
        e2=float(np.max(np.abs(fine[key]-finer[key][::2])))
        convergence[key]=dict(coarse_fine=e1,fine_finer=e2,observed_order=float(np.log2(e1/e2)) if e2>0 and e1>0 else None)
    extra=save_results(finer,p,args.out)
    report=dict(parameters=asdict(p),diagnostics=[dc,df,dff],convergence=convergence,**extra,
        limitations=['Stationary AdS kernel applied to FRW is an approximation; HL screen is necessary, not a proof of error.',
        'CQ is first order, finite-step, finite-FFT; it is not exact time evolution.',
        'No independent bulk Einstein solution; use as a reduced consistency test only.',
        'Static bulk prehistory fixed by initial q; finite-time perturbation initial data.',
        'No spatial phase, vortex nucleation, DESI likelihood, BBN or CMB validation.'])
    (args.out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
