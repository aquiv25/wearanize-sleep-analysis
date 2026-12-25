import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import signal
p='/mnt/user-data/uploads/sub-010_task-sleep_eeg.edf'
f=open(p,'rb');h=f.read(256);ns=int(h[252:256]);nrec=int(h[236:244]);dur=float(h[244:252]);hb=int(h[184:192])
def fl(w):return [f.read(w).decode('latin1').strip() for _ in range(ns)]
lab=fl(16);fl(80);fl(8);pmin,pmax,dmin,dmax=[np.array(fl(8),float) for _ in range(4)];fl(80);n=np.array(fl(8),int)
raw=np.memmap(p,'<i2','r',offset=hb).reshape(nrec,n.sum());off=np.r_[0,np.cumsum(n)]
def get(name):
    i=lab.index(name);d=raw[:,off[i]:off[i+1]].ravel().astype(float)
    return (d-dmin[i])*(pmax[i]-pmin[i])/(dmax[i]-dmin[i])+pmin[i], n[i]/dur
S={k:np.round(get(k)[0]).astype(int) for k in ['PSG_Manual_Scor1','PSG_Manual_Scor2','PSG_USleep_score']}
for k,v in S.items(): print(k,dict(zip(*[a.tolist() for a in np.unique(v,return_counts=True)])))
def kappa(a,b):
    m=(a>=0)&(b>=0);a,b=a[m],b[m];po=(a==b).mean();pe=sum((a==c).mean()*(b==c).mean() for c in range(5));return po,(po-pe)/(1-pe),m.sum()
K=list(S)
for i,j in [(0,1),(0,2),(1,2)]: print(K[i],K[j],kappa(S[K[i]],S[K[j]]))
bands={'delta':(.5,4),'theta':(4,8),'alpha':(8,12),'sigma':(12,15),'beta':(15,30)}
chs=['PSG_C4:A1','PSG_F4:A1','PSG_O2:A1','PSG_EOG1:A2','Zmax_EEGL','Zmax_EEGR']
sos=signal.butter(4,[.3,35],'bandpass',fs=256,output='sos')
X={c:signal.sosfiltfilt(sos,get(c)[0]) for c in chs+['PSG_C4','PSG_A1']}
for c in chs:
    raw_x=get(c)[0];e=X[c][:nrec*7680].reshape(nrec,7680);ptp=np.ptp(e,axis=1)
    lim=np.abs(raw_x)>=0.995*min(abs(get(c)[0].min()),abs(raw_x.max()))
    bad=(ptp>500);flat=(e.std(1)<1)
    print(c,'median std %.1f'%np.median(e.std(1)),'bad>500uV %.1f%%'%(100*bad.mean()),'flat %.1f%%'%(100*flat.mean()))
print('C4 ref check corr', np.corrcoef(X['PSG_C4']-X['PSG_A1'],X['PSG_C4:A1'])[0,1])
st=S['PSG_Manual_Scor1'];names={0:'W',1:'N1',2:'N2',3:'N3',4:'R'}
ep=len(st)
for c in ['PSG_C4:A1','Zmax_EEGR','Zmax_EEGL']:
    e=X[c].reshape(ep,-1);fr,P=signal.welch(e,256,nperseg=1024,average='median')
    tot=P[:,(fr>=.5)&(fr<30)].sum(1)
    print(c,'relative power by stage')
    for s,nm in names.items():
        m=st==s
        if m.any(): print(' ',nm,m.sum(),{b:round(float(np.median(P[m][:,(fr>=l)&(fr<hi)].sum(1)/tot[m])),3) for b,(l,hi) in bands.items()})
# agreement of PSG and ZMax per-epoch log power
def lp(c,l,hi):
    fr,P=signal.welch(X[c].reshape(ep,-1),256,nperseg=1024,average='median');return np.log10(P[:,(fr>=l)&(fr<hi)].sum(1))
for b,(l,hi) in bands.items(): print('corr',b,round(float(np.corrcoef(lp('PSG_F4:A1',l,hi),lp('Zmax_EEGR',l,hi))[0,1]),2))
m=S['PSG_Manual_Scor1'];sleep=np.where(m>0)[0]
if len(sleep):
    on=sleep[0];per=m>=0
    print('onset min',on/2,'TST min',(m>0).sum()/2,'SE',(m>0).sum()/per.sum(),'WASO',((m[on:sleep[-1]+1])==0).sum()/2,'REMlat',(np.where(m==4)[0][0]-on)/2 if (m==4).any() else None)
fig,ax=plt.subplots(3,1,figsize=(12,8.5),sharex=True,constrained_layout=True)
t=np.arange(ep)/120;order={0:4,4:3,1:2,2:1,3:0}
for k,lbl,c in [('PSG_Manual_Scor1','Scorer 1','k'),('PSG_USleep_score','U-Sleep','tab:orange')]:
    y=np.array([order.get(v,np.nan) for v in S[k]],float);ax[0].step(t,y,where='post',color=c,lw=1,label=lbl)
ax[0].set_yticks(range(5),['N3','N2','N1','REM','Wake']);ax[0].legend(loc='upper right',ncol=2);ax[0].set_title('Hypnogram')
for a,c,title in [(ax[1],'PSG_F4:A1','PSG F4–A1'),(ax[2],'Zmax_EEGL','ZMax left (wearable)')]:
    fr,tt,P=signal.spectrogram(X[c],256,nperseg=7680,noverlap=0);k=fr<=25
    im=a.pcolormesh(tt/3600,fr[k],10*np.log10(P[k]+1e-12),vmin=-15,vmax=25,shading='auto',cmap='viridis');a.set_title(title);a.set_ylabel('Hz')
ax[2].set_xlabel('Hours from recording start');fig.colorbar(im,ax=ax[1:],label='dB (µV²/Hz)')
fig.savefig('/mnt/user-data/outputs/sub-010_sleep_overview.png',dpi=140)
print('--hourly')
for c in ['PSG_F4:A1','Zmax_EEGL','Zmax_EEGR']:
    e=X[c].reshape(ep,-1);s=e.std(1)
    print(c,[round(float(np.median(s[h*120:(h+1)*120])),1) for h in range(8)],'share<3uV',round(float((s<3).mean()),3),'share>100',round(float((s>100).mean()),3))
    fr,P=signal.welch(e[s<100],256,nperseg=1024);P=np.median(P,0)
    print('  sigma N2 vs R ratio',)
    fr,Q=signal.welch(e,256,nperseg=1024,average='median');sg=Q[:,(fr>=12)&(fr<15)].sum(1)
    print(' ',float(np.median(sg[st==2])/np.median(sg[st==4])))
print('--left')
def lpw(c,l,hi):
    fr,P=signal.welch(X[c].reshape(ep,-1),256,nperseg=1024,average='median');return np.log10(P[:,(fr>=l)&(fr<hi)].sum(1))
ok=(X['Zmax_EEGL'].reshape(ep,-1).std(1)<100)&(X['PSG_F4:A1'].reshape(ep,-1).std(1)<100)
print('clean',ok.sum(),{b:round(float(np.corrcoef(lpw('PSG_F4:A1',*v)[ok],lpw('Zmax_EEGL',*v)[ok])[0,1]),2) for b,v in bands.items()})
print('--lag')
def env(c,l,h):
    y=signal.sosfiltfilt(signal.butter(4,[l,h],'bandpass',fs=256,output='sos'),X[c]);v=np.log(np.square(y[:nrec*7680]).reshape(-1,256).mean(1)+1e-9);return (v-v.mean())/v.std()
for l,h in [(12,15),(.5,4)]:
    a,b=env('PSG_F4:A1',l,h),env('Zmax_EEGL',l,h);N=len(a)
    cc=signal.correlate(b,a,method='fft')/N;lg=signal.correlation_lags(N,N);m=np.abs(lg)<=600;i=np.argmax(cc[m])
    print(l,h,'best lag s',lg[m][i],'r',round(float(cc[m][i]),2),'r0',round(float(cc[lg==0][0]),2))
print('--seg')
for l,h in [(12,15),(.5,4)]:
    a,b=env('PSG_F4:A1',l,h),env('Zmax_EEGL',l,h);out=[]
    for k in range(8):
        s=slice(k*3600,(k+1)*3600)
        r=[(np.corrcoef(a[s],np.roll(b,-d)[s])[0,1],d) for d in range(-180,181)];v,d=max(r);out.append((d,round(float(v),2)))
    print(l,out)
