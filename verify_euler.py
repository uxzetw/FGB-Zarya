"""Проверки разделов 3.3–3.5: весь полёт и свободное движение."""
import argparse, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import flight_dynamics as fd
import math_model as mm


def orbit(initial, duration, max_step):
    """Явный Эйлер; максимум по каждому подшагу, графики прорежены."""
    x,y,vx,vy,m = initial
    e0 = (vx*vx+vy*vy)/2-fd.MU/math.hypot(x,y)
    j0 = x*vy-y*vx
    de=dj=0.0
    n=math.ceil(duration/max_step)
    stride=max(1,n//4000)
    result=np.empty((n//stride+3,3))
    result[0,0]=result[0,1]=result[0,2]=0
    k=1
    for i in range(n):
        dt=min(max_step,duration-i*max_step)
        r=math.hypot(x,y)
        ax=-fd.MU*x/r**3
        ay=-fd.MU*y/r**3
        x,y,vx,vy,m=fd.euler_step(x,y,vx,vy,m,ax,ay,0.0,330.0,dt)
        e=(vx*vx+vy*vy)/2-fd.MU/math.hypot(x,y)
        j=x*vy-y*vx
        er=(e-e0)/abs(e0)*100
        jr=(j-j0)/abs(j0)*100
        de=max(de,abs(er)); dj=max(dj,abs(jr))
        if (i+1)%stride==0 or i+1==n:
            result[k,0],result[k,1],result[k,2]=min((i+1)*max_step,duration),er,jr
            k+=1
    return result[:k],de,dj,math.hypot(x,y)-fd.R,math.hypot(vx,vy)


def draw_drift(curves,col,ylabel,target,t0):
    fig,ax=plt.subplots(figsize=(7.1,3.55),layout='constrained')
    inset=ax.inset_axes([.10,.59,.46,.34])
    for i,(step,data) in enumerate(curves):
        label=f'{step:g}'.replace('.',',')+' с'
        ax.plot(data[:,0]+t0,data[:,col],label=label,color=mm.COLORS[i],lw=1.5)
        if i>0:
            inset.plot(data[:,0]+t0,data[:,col],color=mm.COLORS[i],lw=1.3)
    for a in (ax,inset):
        a.axhline(0,color='black',lw=.6,ls=':'); a.grid(alpha=.22)
    inset.set_title('Увеличение: шаги 0,01 и 0,001 с',fontsize=8)
    inset.tick_params(labelsize=7)
    ax.set_xlabel('Время от старта, с');ax.set_ylabel(ylabel);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.15),ncol=3,frameon=False)
    mm.save_figure(fig,target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('Проверки Эйлера'))
    p.add_argument('--telemetry',type=Path,default=Path(__file__).with_name('telemetry_continuous_20261214_181433_809445.csv'))
    p.add_argument('--fast',action='store_true',help='Ускорить неизменные формулы через Numba (необязательно)')
    a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    integrate=fd.simulate; orbit_calc=orbit
    if a.fast:
        from numba import njit
        fd.direction_of_thrust=njit(fd.direction_of_thrust)
        fd.acceleration_and_impulse=njit(fd.acceleration_and_impulse)
        fd.euler_step=njit(fd.euler_step)
        integrate=njit(fd.simulate);orbit_calc=njit(orbit)
        mm.simulate=integrate
    rows,times,phases,thrust,measured,dropped,initial=fd.load_flight(a.telemetry)
    mm.check_telemetry(rows,times)
    initial=np.asarray(initial)
    count=mm.count_ascent_samples(phases)
    flight=(times,phases,thrust,dropped,initial)
    ascent=(times[:count],phases[:count],thrust[:count],dropped[:count],initial)
    pars=mm.calibrate_ascent(ascent,measured[:count],np.loadtxt(Path(__file__).with_name('calibration_previous.txt')))
    states=integrate(*flight,.01,*pars,True)
    predictions=[integrate(*flight,step,*pars) for step in (1.,.01,.0001)]
    if not all(np.isfinite(v).all() for v in predictions): raise ValueError('Нечисловое решение')
    diffs=[v-predictions[-1] for v in predictions[:2]]
    mm.draw_convergence(times[:count],[(1.,diffs[0][:count]),(.01,diffs[1][:count])],a.output/'steps.png')
    for col,name,unit in [(0,'высоты','м'),(1,'скорости','м/с'),(2,'массы','кг')]:
        fig,ax=plt.subplots(figsize=(7.2,3.1),layout='constrained')
        mm.plot_step_errors(ax,times,[(1.,diffs[0]),(.01,diffs[1])],col,f'Отклонение {name}, {unit}')
        ax.set_xlabel('Время от старта, с');ax.legend(frameon=False);mm.save_figure(fig,a.output/f'full_{col}.png')
    inds=np.array([i for i,r in enumerate(rows) if r['phase']=='orbital_coast'])
    assert len(inds)>1 and np.all(np.diff(inds)==1)
    lo,hi=int(inds[0]),int(inds[-1]); selection=rows[lo:hi+1]
    assert np.all(thrust[lo:hi+1]==0) and np.min(measured[lo:hi+1,0])>70000
    assert len({r['stage'] for r in selection})==1 and len({r['part_count'] for r in selection})==1
    assert np.all(dropped[lo+1:hi+1]==0)
    start=states[lo]; duration=times[hi]-times[lo]
    np.savetxt(a.output/'states.csv',np.column_stack((times,states)),delimiter=',',header='time_s,x_m,y_m,vx_m_s,vy_m_s,mass_kg',comments='')
    curves=[];table=[]
    for step in (.1,.01,.001):
        data,de,dj,h,v=orbit_calc(start,duration,step)
        curves.append((step,data));table.append([step,de,dj,h,v])
    draw_drift(curves,1,'Изменение энергии, %',a.output/'energy.png',times[lo])
    draw_drift(curves,2,'Изменение момента импульса, %',a.output/'momentum.png',times[lo])
    stats={'parameters':pars.tolist(),'ascent_max': [np.max(np.abs(v[:count]),axis=0).tolist() for v in diffs], 'full_max':[np.max(np.abs(v),axis=0).tolist() for v in diffs], 'orbital_interval':[float(times[lo]),float(times[hi])], 'orbital_initial':start.tolist(), 'orbital_table':table,'orbital_delta':[abs(table[1][3]-table[2][3]),abs(table[1][4]-table[2][4])], 'min_altitude':float(np.min(measured[lo:hi+1,0]))}
    (a.output/'verification.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
