"""Диагностика баланса массы и воспроизводимый подбор H_i.
Запуск после math_model.py: python mass_audit.py
Для быстрого пересчёта исходной модели нужна numba.
"""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import baseline_flight_dynamics as old
import math_model as mm
from numba import njit
from scipy.optimize import minimize_scalar

ROOT=Path(__file__).resolve().parent
LOG=ROOT/'telemetry_continuous_20261214_181433_809445.csv'
OUT=ROOT/'Графики и результаты'

def main():
    with LOG.open(newline='',encoding='utf-8') as f:
        by_time={float(row['time_s']):row for row in csv.DictReader(f)}
    rows=[by_time[k] for k in sorted(by_time)]
    t=np.array(sorted(by_time))
    def col(k): return np.array([float(r[k]) for r in rows])
    F,h,m,mp,s,pc=[col(k) for k in ('thrust_N','altitude_m','mass_kg','monopropellant','stage','part_count')]
    dt=np.diff(t); dm=-np.diff(m); j=(F[:-1]+F[1:])*dt/(2*old.G0); hmid=(h[1:]+h[:-1])/2
    idx=np.flatnonzero((s[:-1]==7)&(s[1:]==7)&(pc[:-1]==pc[1:])&(F[:-1]>100)&(F[1:]>100)&(dm>0))
    train=idx[:int(len(idx)*.65)]; val=idx[len(train):]
    def burn(H,inds):return j[inds]/(330-50*np.exp(-np.maximum(hmid[inds],0)/H))
    fit=minimize_scalar(lambda H: np.sum((burn(H,train)-dm[train])**2),bounds=(3000,10000),method='bounded').x
    rcs=(np.array([r['phase']=='circularization_coast' for r in rows[1:]]))&(F[:-1]==0)&(F[1:]==0)&(pc[:-1]==pc[1:])&(-np.diff(mp)>.001)
    ratio=float(dm[rcs].sum()/(-np.diff(mp)[rcs].sum()))
    # исходная модель с прежними формулами, собственной калибровкой
    old.direction_of_thrust=njit(old.direction_of_thrust);old.acceleration_and_impulse=njit(old.acceleration_and_impulse);old.euler_step=njit(old.euler_step);sim=njit(old.simulate)
    rr,tt,p,th,meas,d,initial=old.load_flight(LOG);initial=np.asarray(initial);n=mm.count_ascent_samples(p)
    mm.simulate=sim
    pars=mm.calibrate_ascent((tt[:n],p[:n],th[:n],d[:n],initial),meas[:n],np.loadtxt(ROOT/'calibration_previous.txt'))
    before=sim(tt,p,th,d,initial,.01,*pars)
    new=np.loadtxt(OUT/'model.csv',delimiter=',',skiprows=1)
    assert np.allclose(t,new[:,0]); after=new[:,4:7]
    e0=before[:,2]-m;e1=after[:,2]-m
    phase=[0,1, int(np.argmin(abs(t-101.80))),n-1,int(np.argmin(abs(t-511.22))),int(np.argmin(abs(t-2688.05))),len(t)-1]
    result={'fit_scale_height_m':float(fit),'fit_intervals':len(train),'held_out_intervals':len(val),'fit_end_time_s':float(t[train[-1]+1]),'held_out_signed_error_old_kg':float(np.sum(dm[val]-burn(5000,val))),'held_out_signed_error_new_kg':float(np.sum(dm[val]-burn(fit,val))), 'fit_rcs_intervals':int(rcs.sum()),'fit_rcs_density_kg_per_unit':ratio,'rcs_consumed_without_separation_units':float(np.maximum(-np.diff(mp),0)[pc[:-1]==pc[1:]].sum()),'mass_residual_checkpoints':[[float(t[i]),float(e0[i]),float(e1[i])] for i in phase], 'final_mass_before_kg':float(before[-1,2]),'final_mass_after_kg':float(after[-1,2]),'final_mass_ksp_kg':float(m[-1])}
    OUT.mkdir(exist_ok=True)
    (OUT/'mass_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savetxt(OUT/'mass_residual.csv',np.column_stack((t,m,before[:,2],after[:,2],e0,e1)),delimiter=',',header='time_s,ksp_mass_kg,old_model_mass_kg,new_model_mass_kg,old_residual_kg,new_residual_kg',comments='')
    fig,ax=plt.subplots(figsize=(7.1,3.8),layout='constrained');ax.plot(t/60,e0,label='Исходная модель',lw=1.6);ax.plot(t/60,e1,label='Уточнённая модель',lw=1.6);ax.axhline(0,color='black',lw=.8,ls=':');ax.set(xlabel='Время от старта, мин',ylabel='Модель − KSP, кг');ax.grid(alpha=.22);ax.legend(loc='best',frameon=False)
    fig.savefig(OUT/'mass_residual.png',dpi=220);plt.close(fig)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
