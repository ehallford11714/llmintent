// OpenCL 1.2. Every work group contains 64 lanes. Scratch arrays used for
// reduction are shared only within a group. Return the result to all lanes
// before any subsequent reduction reuses that local storage.
#define L get_local_id(0)
#define I get_global_id(0)
#define G get_group_id(0)
#define STEP 64
#define F global float*
#define R global const float*

inline float reduce64(local float *a, float value, int peak) {
    a[L]=value;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int n=32; n; n/=2) {
        if (L<n) a[L]=peak ? fmax(a[L],a[L+n]) : a[L]+a[L+n];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float result=a[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return result;
}

kernel void embedding(R table, R positions, F x, uint id, uint pos,
                      uint width, uint learned) {
    if (I<width) x[I]=table[(size_t)id*width+I]+(learned?positions[(size_t)pos*width+I]:0.0f);
}

kernel void dense(R w, R x, F y, uint cols, uint bias) {
    local float a[STEP];
    float acc=0;
    for (size_t j=L;j<cols;j+=STEP) acc=fma(x[j],w[G*cols+j],acc);
    float answer=reduce64(a,acc,0);
    if (!L) y[G]=answer+(bias?w[get_num_groups(0)*cols+G]:0.0f);
}

kernel void normalize(R x,F y,R param,uint width,float eps,uint centered) {
    local float a[STEP];
    size_t start=G*width;
    float sum=0;
    if (centered) {
        for (size_t i=L;i<width;i+=STEP) sum+=x[start+i];
        sum=reduce64(a,sum,0)/width;
    }
    float ss=0;
    for (size_t i=L;i<width;i+=STEP) {
        float v=x[start+i]-sum;
        ss=fma(v,v,ss);
    }
    float inv=rsqrt(reduce64(a,ss,0)/width+eps);
    for (size_t i=L;i<width;i+=STEP)
        y[start+i]=(x[start+i]-sum)*inv*param[i]+(centered?param[width+i]:0.0f);
}

kernel void unpack(R all,F q,F k,F v,uint n) {
    if (I<n) {q[I]=all[I];k[I]=all[n+I];v[I]=all[2*n+I];}
}

kernel void rotary(F x,uint count,uint d,float theta,uint pos) {
    if (I>=count/2) return;
    size_t i=I%(d/2), j=(I/(d/2))*d+i;
    float angle=pos/pow(theta,(2.0f*i)/d);
    float c=cos(angle), s=sin(angle), u=x[j],v=x[j+d/2];
    x[j]=u*c-v*s; x[j+d/2]=v*c+u*s;
}

kernel void remember(R k,R v,F keys,F vals,uint kd,uint pos) {
    if (I<kd) {
        size_t j=(size_t)pos*kd+I;
        keys[j]=k[I]; vals[j]=v[I];
    }
}

// GQA maps each group of query heads to one shared KV head. Only the
// initialized prefix participates in the causal softmax.
kernel void attention(R q,R keys,F p,uint d,uint kd,uint group,uint t) {
    local float a[STEP];
    size_t h=G, offset=(h/group)*d;
    float peak=-INFINITY;
    for(size_t i=L;i<t;i+=STEP) {
        float score=0;
        for (size_t j=0;j<d;j++) score=fma(q[h*d+j],keys[i*kd+offset+j],score);
        score*=rsqrt((float)d);
        p[h*t+i]=score;
        peak=fmax(peak,score);
    }
    peak=reduce64(a,peak,1);
    float sum=0;
    for(size_t i=L;i<t;i+=STEP) {
        float e=exp(p[h*t+i]-peak);
        p[h*t+i]=e; sum+=e;
    }
    sum=reduce64(a,sum,0);
    for(size_t i=L;i<t;i+=STEP) p[h*t+i]/=sum;
}

kernel void mix_values(R p,R vals,F z,uint d,uint kd,uint group,uint t,uint qd) {
    if (I>=qd) return;
    size_t h=I/d, offset=(h/group)*d+I%d;
    float f=0;
    for(size_t i=0;i<t;i++) f=fma(p[h*t+i],vals[i*kd+offset],f);
    z[I]=f;
}

kernel void residual(F x,R update,uint n) { if(I<n) x[I]+=update[I]; }
kernel void activate(F up,R gate,uint n,uint gated) {
    if(I>=n) return;
    float u=up[I];
    if (gated) {
        float g=gate[I]; up[I]=u*(g/(1.0f+exp(-g)));
    } else {
        up[I]=u*0.5f*(1.0f+tanh(0.7978846f*(u+0.044715f*u*u*u)));
    }
}

kernel void intervene(F x,R donor,R mask,uint start,uint n,uint op,float coefficient) {
    local float a[STEP];
    float factor=0;
    if (op==4) {
        float d=0, norm=0;
        for (size_t i=L;i<n;i+=STEP) if(mask[i]) {
            d=fma(x[start+i],donor[i],d);
            norm=fma(donor[i],donor[i],norm);
        }
        d=reduce64(a,d,0);
        norm=reduce64(a,norm,0);
        factor=d/norm;
    }
    for(size_t i=L;i<n;i+=STEP) if(mask[i]) {
        float v=x[start+i];
        x[start+i]=op==0?0.0f:op==1?v*coefficient:op==2?donor[i]:
                     op==3?v+coefficient*donor[i]:v-coefficient*factor*donor[i];
    }
}

// Compact result table. Token indices are transported as raw uint bits.
inline uint best(local float *scores,local uint *ids,float score,uint id) {
    scores[L]=score; ids[L]=id;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int n=32;n;n/=2) {
        if (L<n && (scores[L+n]>scores[L] ||
            (scores[L+n]==scores[L] && ids[L+n]<ids[L]))) {
            scores[L]=scores[L+n];ids[L]=ids[L+n];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    uint winner=ids[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return winner;
}

kernel void predict(R scores,F seen,F result,uint n,float penalty) {
    local float a[STEP];local uint b[STEP];
    uint id=0xffffffffu;float peak=-INFINITY;
    for (size_t i=L;i<n;i+=STEP) {
        float v=scores[i];
        if (!isfinite(v)) { peak=INFINITY;id=0xffffffffu;break; }
        if (seen[i]) v=v<0.0f?v*penalty:v/penalty;
        if (v>peak) {id=i;peak=v;}
    }
    uint winner=best(a,b,peak,id);
    if (!L) {
        if (winner<n) seen[winner]=1;
        result[0]=as_float(winner);
    }
}

kernel void report(R scores,F scratch,F result,uint n,uint k,uint target) {
    local float a[STEP];local uint b[STEP];
    float peak=-INFINITY;
    for(size_t i=L;i<n;i+=STEP) {
        float v=scores[i]; scratch[i]=v;
        peak=isfinite(v)?fmax(peak,v):INFINITY;
    }
    peak=reduce64(a,peak,1);
    if (!isfinite(peak)) { if (!L) result[0]=NAN; return; }
    float sum=0, weighted=0;
    for(size_t i=L;i<n;i+=STEP){
        float v=scores[i]-peak, e=exp(v);
        sum+=e; if(e>0) weighted+=v*e;
    }
    sum=reduce64(a,sum,0);
    weighted=reduce64(a,weighted,0);
    if (!L) result[0]=log(sum)-weighted/sum;
    for(uint j=0;j<=k;j++){
        uint id=target;
        if (j<k) {
            float v=-INFINITY;
            id=0xffffffffu;
            for(size_t i=L;i<n;i+=STEP) if(scratch[i]>v){v=scratch[i];id=i;}
            id=best(a,b,v,id);
        }
        if (!L && id<n) {
            result[1+3*j]=as_float(id);
            result[2+3*j]=scores[id];
            result[3+3*j]=exp(scores[id]-peak)/sum;
            scratch[id]=-INFINITY;
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
}
