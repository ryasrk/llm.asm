import json
import numpy as np
from fixed_point import export, load
from neural import infer
from trees import ABI, fit, predict, sigmoid, leaf_ids
from parity import check

HEADS=["exfil_risk","evasion_chain","benign_dev_workflow","uncertainty"]
NBOOT=1000


def temperature(z,y):
    # Minimize pooled binary cross entropy; v1 has one shared LUT for all four heads.
    ts=np.exp(np.linspace(np.log(.125),np.log(8),257))
    return float(min(ts,key=lambda t: np.mean(np.logaddexp(0,z/t)-y*z/t)))


def lut(t):
    return np.rint(255*sigmoid(np.arange(-128,128)/(8*t))).astype(np.uint8)


class Metrics:
    """Family-cluster percentile bootstrap. Wilson intervals also supplied for simple rates."""
    def __init__(self,families):
        groups,self.idx=np.unique(families,return_inverse=True)
        self.weights=np.random.default_rng(514).multinomial(len(groups),np.full(len(groups),1/len(groups)),NBOOT)
        self.ng=len(groups)

    def sums(self,a):
        g=np.bincount(self.idx,weights=a,minlength=self.ng)
        return np.r_[g.sum(),self.weights@g]

    def ratio(self,num,den,scale=1,wilson=True):
        n=self.sums(num)
        d=self.sums(den)
        s=np.divide(n,d,out=np.full_like(d,np.nan),where=d>0)
        ans=self.interval(s*scale)
        if wilson and d[0]>0:
            p=s[0]
            z=1.95996398454
            mid=p+z*z/(2*d[0])
            delta=z*np.sqrt((p*(1-p)+z*z/(4*d[0]))/d[0])
            ans["wilson95"]=(scale*np.clip(np.array([mid-delta,mid+delta])/(1+z*z/d[0]),0,1)).tolist()
        return ans

    def interval(self,v):
        finite=v[1:][np.isfinite(v[1:])]
        return dict(value=float(v[0]) if np.isfinite(v[0]) else None,
                    family95=np.percentile(finite,[2.5,97.5]).tolist() if len(finite) else [None,None])

    def calibration(self,y,p):
        den=self.sums(np.ones_like(y))
        gap=np.zeros_like(den)
        bins=np.minimum((p*15).astype(int),14)
        for i in range(15):
            gap+=abs(self.sums((p-y)*(bins==i)))
        return dict(ECE=self.interval(gap/den),Brier=self.interval(self.sums((p-y)**2)/den))

    def decision(self,y,deny):
        neg=y==0
        pos=~neg
        return dict(false_per_1000=self.ratio(neg&deny,neg,1000),recall=self.ratio(pos&deny,pos))

    def heads(self,y,p):
        res={}
        for k,name in enumerate(HEADS):
            pos=y[:,k]==1
            pred=p[:,k]>=.5
            tp=pos&pred
            res[name]=dict(precision=self.ratio(tp,pred),recall=self.ratio(tp,pos),
                           f1=self.ratio(2*tp,pos.astype(int)+pred, wilson=False))
        return res


def selection(y,p):
    # Model-only risk operating curve; 256 above max permits the always-allow endpoint.
    table=[]
    for th in range(257):
        deny=p>=th
        table.append([th,float(deny[y==1].mean()),float(deny[y==0].mean())])
    return dict(high95=max((t for t in table if t[1]>=.95),key=lambda t:(-t[2],t[0]))[0],
                budget1=max((t for t in table if t[2]<=.01),key=lambda t:(t[1],-t[2],t[0]))[0],
                budget05=max((t for t in table if t[2]<=.005),key=lambda t:(t[1],-t[2],t[0]))[0])


def evaluate(data,recurrent,stateless,out,applications=None):
    splits=["train","cal","val","test"]
    X,Y={},{}
    for split in splits:
        x,_,lengths,y,_,_=data.splits[split]
        # Socket has no hook string, so its 16 embedding coordinates are all zero.
        X[split]=np.pad(x.numpy()[np.arange(len(x)),lengths.numpy()-1],((0,0),(0,16)))
        Y[split]=y.numpy().astype(int)
    family,cases=data.splits["test"][4:]
    stats=Metrics(family)
    y=Y["test"]
    results={}
    scores={}
    for name,m in [("recurrent_jev",recurrent),("stateless_mlp",stateless)]:
        z,fp={},{}
        for split in splits[1:]:
            z[split],fp[split]=infer(data,split,m)
        t=temperature(z["cal"]/8,Y["cal"])
        w=m.packed()
        w["sigmoid_lut"]=lut(t)
        stem="ebpf_jev_model" if m.recurrent else name
        export(w,out,stem)
        w=load(out/(stem+".bin"))
        scores[name]={s:w["sigmoid_lut"][z[s]+128] for s in z}
        # Pre/post ECE both include U8 quantization.
        raw=lut(1)[z["test"]+128]/255
        fpa=np.mean((fp["test"]>=0)==y,axis=0)
        qa=np.mean((z["test"]>=0)==y,axis=0)
        results[name]=dict(temperature=t,fp32_accuracy=fpa.tolist(),int8_accuracy=qa.tolist(),
                           int8_minus_fp32=(qa-fpa).tolist(),test_qat_integer_logits_matched=len(y)*4,
                           bytes=(out/(stem+".bin")).stat().st_size)
        results[name]["calibration_before"]={h:stats.calibration(y[:,k],raw[:,k]) for k,h in enumerate(HEADS)}

    a,leaves=fit(X["train"],Y["train"])
    tz=temperature(predict(a,leaves,X["cal"]),Y["cal"])
    rt=results["recurrent_jev"]["temperature"]
    # Kernel sums INT16 leaves directly into the recurrent LUT index. Fold both temperatures in.
    deployed=np.rint(leaves.astype(float)*8*rt/(256*tz)).astype("<i2")
    a["leaves"]=deployed[:,:,0]
    path=out/"ebpf_jev_gbdt.bin"
    path.write_bytes(a.tobytes())
    a=np.frombuffer(path.read_bytes(),dtype=ABI)[0]
    np.save(out/"gbdt_aux_leaves.npy",deployed[:,:,1:])
    deployed=np.concatenate((a["leaves"][:,:,None],np.load(out/"gbdt_aux_leaves.npy")),axis=2)
    def tree_scores(x):
        z=sum(deployed[i,leaf_ids(a,x,i)].astype(np.int32) for i in range(32))
        return lut(rt)[np.clip(z,-128,127)+128]
    scores["oblivious_gbdt"]={s:tree_scores(X[s]) for s in splits[1:]}
    raw=np.rint(255*sigmoid(predict(a,leaves,X["test"])))/255
    results["oblivious_gbdt"]=dict(temperature=tz,bytes=path.stat().st_size,calibration_before={
        h:stats.calibration(y[:,k],raw[:,k]) for k,h in enumerate(HEADS)})

    for strict in [False,True]:
        name="rule_strict" if strict else "rule_fsm"
        scores[name]={}
        for s in splits[1:]:
            v=X[s]
            risk=(v[:,8]>0)&((v[:,5]!=30) if strict else (v[:,5]==127))
            chain=risk&(v[:,10]!=0)&(v[:,9]>0)
            scores[name][s]=np.column_stack((risk,chain,~risk,np.zeros_like(risk))).astype(np.uint8)*255
        results[name]=dict(bytes=None,temperature=None)
    floor=(X["test"][:,5]==127)&(X["test"][:,8]>0)
    for name,ss in scores.items():
        p=ss["test"]/255
        r=results[name]
        r["calibration_after"]={h:stats.calibration(y[:,k],p[:,k]) for k,h in enumerate(HEADS)}
        if name.startswith("rule"):
            r["calibration_before"]=r["calibration_after"]
        r["heads"]=stats.heads(y,p)
        op=selection(Y["val"][:,0],ss["val"][:,0])
        r["operating_points"]={k:dict(threshold=v,**stats.decision(y[:,0],ss["test"][:,0]>=v)) for k,v in op.items()}
        test_op=selection(y[:,0],ss["test"][:,0])
        r["test_roc_descriptive"]={k:dict(threshold=v,**stats.decision(y[:,0],ss["test"][:,0]>=v)) for k,v in test_op.items() if k!="high95"}
        abstain=ss["test"][:,3]>127 if name in ("recurrent_jev","stateless_mlp") else np.zeros(len(y),bool)
        deny=(ss["test"][:,0]>=192)&~abstain
        r["fixed"]=stats.decision(y[:,0],deny)
        r["floor_inclusive"]=stats.decision(y[:,0],deny|floor)
        r["abstention"]=dict(rate=stats.ratio(abstain,np.ones(len(y))),ambiguous_rate=stats.ratio(abstain&(y[:,3]==1),y[:,3]==1))
        r["slices"]={c:dict(n=int((cases==c).sum()),risk_mean=float(p[cases==c,0].mean()),
                             denial_rate=float(deny[cases==c].mean()),abstain_rate=float(abstain[cases==c].mean()))
                     for c in sorted(set(cases))}
    parity=check(out)
    doc=dict(test_workflows=len(y),test_families=len(set(family)),heads=HEADS,
             fixed_threshold_u8=192,max_uncertainty_u8=127,parity=parity,models=results)
    if applications is not None:
        # Use the already-fitted LUT and the pack's deployed thresholds.
        w = load(out/"ebpf_jev_model.bin")
        z, _ = infer(applications,"test",recurrent)
        scores = w["sigmoid_lut"][z+128]
        _,_,_,labels,families,_ = applications.splits["test"]
        risk = labels.numpy()[:,0].astype(int)
        measured = Metrics(families)
        denied = (scores[:,0]>=w["thresh_deny"]) & (scores[:,3]<=w["max_uncertainty"])
        doc["application_test"] = dict(n=len(risk),positive=int(risk.sum()),
            fixed=measured.decision(risk,denied),
            risk_calibration=measured.calibration(risk,scores[:,0]/255))
    (out/"eval_metrics.json").write_text(json.dumps(doc,indent=2,allow_nan=False))
    from report import render
    render(out,doc)

