package cl.mc3d.kai.kokoro;

import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.Callable;
import java.util.concurrent.ForkJoinTask;
import java.util.function.IntConsumer;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/** Hybrid CPU/CUDA tensor primitives for Kokoro. Batch size is intentionally 1. */
final class KAIKokoroMath {
    private KAIKokoroMath(){}
    static float sigmoid(float x){return x>=0?(float)(1.0/(1.0+Math.exp(-x))):(float)(Math.exp(x)/(1.0+Math.exp(x)));}
    static float geluNew(float x){double c=Math.sqrt(2.0/Math.PI);return (float)(0.5*x*(1.0+Math.tanh(c*(x+0.044715*x*x*x))));}
    static float leaky(float x,float a){return x>=0?x:a*x;}

    private static final VectorSpecies<Float> F32 = FloatVector.SPECIES_256;
    private static final int CONV_THREADS = Math.max(1, Integer.getInteger("kai.kokoro.conv.threads",
            Math.min(12, Runtime.getRuntime().availableProcessors())));
    private static final long CONV_PARALLEL_MIN_OPS = Math.max(1L, Long.getLong("kai.kokoro.conv.parallelMinOps", 350_000L));
    private static final long CONVT_PARALLEL_MIN_OPS = Math.max(1L, Long.getLong("kai.kokoro.convTranspose.parallelMinOps", 250_000L));
    private static final long CONV_THREADS_8_MIN_OPS = Math.max(1L, Long.getLong("kai.kokoro.conv.threads8MinOps", 40_000_000L));
    private static final long CONV_THREADS_12_MIN_OPS = Math.max(CONV_THREADS_8_MIN_OPS, Long.getLong("kai.kokoro.conv.threads12MinOps", 180_000_000L));
    private static final ForkJoinPool CONV_POOL = new ForkJoinPool(CONV_THREADS);
    private static final ThreadLocal<Integer> CONV_THREAD_BUDGET = new ThreadLocal<>();
    private static final ThreadLocal<Boolean> FORCE_CPU = ThreadLocal.withInitial(() -> Boolean.FALSE);
    private static final Map<String,Boolean> CONV_GEOMETRY_GATE = new ConcurrentHashMap<>();
    private static final Map<String,Boolean> CONVT_GEOMETRY_GATE = new ConcurrentHashMap<>();
    private static final boolean VECTOR_FASTPATH_REQUESTED = Boolean.parseBoolean(System.getProperty("kai.kokoro.vector", "true"));
    private static final boolean VECTOR_FASTPATH = VECTOR_FASTPATH_REQUESTED && certifyVectorFastPath();
    private enum GpuRoute { GPU, CPU }
    private static final boolean CUDA_REQUESTED = Boolean.parseBoolean(System.getProperty("kai.kokoro.cuda", "true"));
    private static final long CUDA_CONV_MIN_OPS = Math.max(1L, Long.getLong("kai.kokoro.cuda.convMinOps", 5_000_000L));
    private static final double CUDA_MIN_SPEEDUP = Math.max(1.0, Double.parseDouble(System.getProperty("kai.kokoro.cuda.minSpeedup", "1.05")));
    private static final Map<String,GpuRoute> CUDA_CONV_ROUTES = new ConcurrentHashMap<>();
    private static final Map<String,GpuRoute> CUDA_CONVT_ROUTES = new ConcurrentHashMap<>();
    private static volatile KAIKokoroCudaEngine CUDA_ENGINE;
    private static volatile boolean CUDA_INIT_ATTEMPTED;
    private static final Object CUDA_LOCK = new Object();
    private static final Map<Map<String,KAIKokoroTensor>,Map<String,float[]>> EFFECTIVE_WEIGHT_CACHE =
            Collections.synchronizedMap(new IdentityHashMap<>());

    static float[][] linear(float[][] x,KAIKokoroTensor w,KAIKokoroTensor b){
        long st=System.nanoTime();
        float[][] y;
        if(VECTOR_FASTPATH && w.dim(1)>=F32.length()){y=linearVector(x,w,b);KAIKokoroProfiler.linearVector();}
        else {y=linearScalar(x,w,b);KAIKokoroProfiler.linearScalar();}
        KAIKokoroProfiler.op("linear",System.nanoTime()-st);
        return y;
    }
    static float[][] linearScalar(float[][] x,KAIKokoroTensor w,KAIKokoroTensor b){
        int t=x.length,out=w.dim(0),in=w.dim(1);float[][] y=new float[t][out];float[] wd=w.data(),bd=b==null?null:b.data();
        for(int r=0;r<t;r++)for(int o=0;o<out;o++){double sum=bd==null?0:bd[o];int q=o*in;for(int i=0;i<in;i++)sum+=(double)x[r][i]*wd[q+i];y[r][o]=(float)sum;}return y;
    }
    static float[][] linearVector(float[][] x,KAIKokoroTensor w,KAIKokoroTensor b){
        int rows=x.length,out=w.dim(0),in=w.dim(1);float[][] y=new float[rows][out];float[] wd=w.data(),bd=b==null?null:b.data();
        int upper=F32.loopBound(in);
        for(int r=0;r<rows;r++){float[] xr=x[r];for(int o=0;o<out;o++){
            int q=o*in;FloatVector acc=FloatVector.zero(F32);int i=0;
            for(;i<upper;i+=F32.length())acc=FloatVector.fromArray(F32,xr,i).fma(FloatVector.fromArray(F32,wd,q+i),acc);
            double sum=(bd==null?0:bd[o])+acc.reduceLanes(VectorOperators.ADD);
            for(;i<in;i++)sum+=(double)xr[i]*wd[q+i];y[r][o]=(float)sum;
        }}return y;
    }
    static float[][] layerNorm(float[][] x,KAIKokoroTensor gamma,KAIKokoroTensor beta,double eps){
        float[] g=gamma==null?null:gamma.data(),b=beta==null?null:beta.data();float[][] y=new float[x.length][];
        for(int r=0;r<x.length;r++){int n=x[r].length;float[] z=new float[n];double m=0;for(float v:x[r])m+=v;m/=n;double vv=0;for(float v:x[r]){double d=v-m;vv+=d*d;}vv/=n;double inv=1/Math.sqrt(vv+eps);for(int i=0;i<n;i++){double q=(x[r][i]-m)*inv;if(g!=null)q*=g[i];if(b!=null)q+=b[i];z[i]=(float)q;}y[r]=z;}return y;
    }
    static float[][] transpose(float[][] x){if(x.length==0)return new float[0][0];float[][] y=new float[x[0].length][x.length];for(int i=0;i<x.length;i++)for(int j=0;j<x[i].length;j++)y[j][i]=x[i][j];return y;}
    static float[][] concatCols(float[][] a,float[] style){float[][] y=new float[a.length][a[0].length+style.length];for(int i=0;i<a.length;i++){System.arraycopy(a[i],0,y[i],0,a[i].length);System.arraycopy(style,0,y[i],a[i].length,style.length);}return y;}
    static float[][] concatChannels(float[][]... xs){int time=xs[0][0].length,c=0;for(float[][]x:xs)c+=x.length;float[][]y=new float[c][time];int o=0;for(float[][]x:xs){for(float[] row:x){int n=Math.min(time,row.length);System.arraycopy(row,0,y[o],0,n);o++;}}return y;}
    static float[][] cropTime(float[][]x,int n){float[][]y=new float[x.length][n];for(int c=0;c<x.length;c++){if(x[c].length>=n)System.arraycopy(x[c],0,y[c],0,n);else{System.arraycopy(x[c],0,y[c],0,x[c].length);}}return y;}

    static float[][] biLstm(float[][] input,Map<String,KAIKokoroTensor> ts,String prefix){
        float[][] f=lstmDirection(input,ts,prefix,false),r=lstmDirection(input,ts,prefix,true);int T=input.length,H=f[0].length;float[][]o=new float[T][H*2];for(int t=0;t<T;t++){System.arraycopy(f[t],0,o[t],0,H);System.arraycopy(r[t],0,o[t],H,H);}return o;
    }
    private static float[][] lstmDirection(float[][] input,Map<String,KAIKokoroTensor>ts,String p,boolean rev){
        return lstmDirectionImpl(input,ts,p,rev,VECTOR_FASTPATH);
    }
    static float[][] lstmDirectionForTest(float[][] input,Map<String,KAIKokoroTensor>ts,String p,boolean rev,boolean vector){
        return lstmDirectionImpl(input,ts,p,rev,vector);
    }
    private static float[][] lstmDirectionImpl(float[][] input,Map<String,KAIKokoroTensor>ts,String p,boolean rev,boolean vectorRequested){
        long st=System.nanoTime();
        String s=rev?"_reverse":"";KAIKokoroTensor wih=req(ts,p+".weight_ih_l0"+s),whh=req(ts,p+".weight_hh_l0"+s),bih=req(ts,p+".bias_ih_l0"+s),bhh=req(ts,p+".bias_hh_l0"+s);
        int T=input.length,H=whh.dim(1),I=wih.dim(1);float[][]out=new float[T][H];float[]h=new float[H],c=new float[H],gates=new float[4*H],nh=new float[H],nc=new float[H];float[]wi=wih.data(),wh=whh.data(),bi=bih.data(),bh=bhh.data();
        boolean vector=vectorRequested && I>=F32.length() && H>=F32.length();
        for(int step=0;step<T;step++){
            int tt=rev?T-1-step:step;float[]xt=input[tt];
            for(int g=0;g<4*H;g++){
                double v=bi[g]+bh[g];int oi=g*I,oh=g*H;
                if(vector){
                    v+=dotVector(xt,0,wi,oi,I);
                    v+=dotVector(h,0,wh,oh,H);
                }else{
                    for(int i=0;i<I;i++)v+=(double)wi[oi+i]*xt[i];
                    for(int j=0;j<H;j++)v+=(double)wh[oh+j]*h[j];
                }
                gates[g]=(float)v;
            }
            for(int j=0;j<H;j++){float ii=sigmoid(gates[j]),ff=sigmoid(gates[H+j]),gg=(float)Math.tanh(gates[2*H+j]),oo=sigmoid(gates[3*H+j]);nc[j]=ff*c[j]+ii*gg;nh[j]=oo*(float)Math.tanh(nc[j]);}
            float[]tmp=h;h=nh;nh=tmp;tmp=c;c=nc;nc=tmp;System.arraycopy(h,0,out[tt],0,H);
        }
        if(vector)KAIKokoroProfiler.lstmVector();else KAIKokoroProfiler.lstmScalar();
        KAIKokoroProfiler.op("lstm.direction",System.nanoTime()-st);
        return out;
    }
    private static double dotVector(float[]a,int ao,float[]b,int bo,int n){
        int upper=F32.loopBound(n),i=0;FloatVector acc=FloatVector.zero(F32);
        for(;i<upper;i+=F32.length())acc=FloatVector.fromArray(F32,a,ao+i).fma(FloatVector.fromArray(F32,b,bo+i),acc);
        double sum=acc.reduceLanes(VectorOperators.ADD);for(;i<n;i++)sum+=(double)a[ao+i]*b[bo+i];return sum;
    }

    static float[][] conv1d(float[][]x,float[]w,int out,int inPerGroup,int k,float[]bias,int stride,int pad,int dilation,int groups){
        long st=System.nanoTime();
        int T=(x==null||x.length==0||x[0]==null)?0:x[0].length;
        String geometry=convGeometryKey(out,inPerGroup,k,stride,pad,dilation,groups,T);
        int outT=T<=0?0:(T+2*pad-dilation*(k-1)-1)/stride+1;
        long ops=(long)out*Math.max(0,outT)*inPerGroup*k;
        GpuRoute route=CUDA_CONV_ROUTES.get(geometry);
        if(route==GpuRoute.GPU){
            KAIKokoroCudaEngine ce=cudaEngineOrNull();
            if(ce!=null){
                try{
                    KAIKokoroCudaEngine.Run gr=ce.conv1d(x,w,bias,out,inPerGroup,k,stride,pad,dilation,groups);
                    long ns=System.nanoTime()-st;
                    KAIKokoroProfiler.op("conv1d",ns);KAIKokoroProfiler.convGpu(gr.h2dNs(),gr.kernelNs(),gr.d2hNs());
                    KAIKokoroProfiler.convGeometryGpu(geometry,ns);
                    return gr.output();
                }catch(Throwable ex){
                    CUDA_CONV_ROUTES.put(geometry,GpuRoute.CPU);
                    KAIKokoroLog.out("[KAI-KOKORO-CUDA]","op=conv1d geometry="+geometry+" route=CPU reason=runtime-failure "+ex);
                }
            }else CUDA_CONV_ROUTES.put(geometry,GpuRoute.CPU);
        }

        boolean vectorTimeEligible=VECTOR_FASTPATH && stride==1 && x!=null && x.length>0 && T>=F32.length();
        boolean vectorKernelEligible=VECTOR_FASTPATH && stride>1 && dilation==1 && k>=F32.length() && x!=null && x.length>0;
        boolean vector=false;long cpuNs;
        float[][] y;
        if(vectorTimeEligible || vectorKernelEligible){
            long c0=System.nanoTime();
            y=vectorTimeEligible
                    ?conv1dVectorTimeDilated(x,w,out,inPerGroup,k,bias,pad,dilation,groups)
                    :conv1dVectorKernelStrided(x,w,out,inPerGroup,k,bias,stride,pad,groups);
            cpuNs=System.nanoTime()-c0;
            Boolean gated=CONV_GEOMETRY_GATE.get(geometry);
            if(gated==null){
                gated=gateRealConvGeometry(geometry,x,w,y,out,inPerGroup,k,bias,stride,pad,dilation,groups);
                CONV_GEOMETRY_GATE.put(geometry,gated);
            }
            if(gated){vector=true;KAIKokoroProfiler.convVector();}
            else {c0=System.nanoTime();y=conv1dScalar(x,w,out,inPerGroup,k,bias,stride,pad,dilation,groups);cpuNs=System.nanoTime()-c0;KAIKokoroProfiler.convScalar();}
        }else{long c0=System.nanoTime();y=conv1dScalar(x,w,out,inPerGroup,k,bias,stride,pad,dilation,groups);cpuNs=System.nanoTime()-c0;KAIKokoroProfiler.convScalar();}

        if(route==null && CUDA_REQUESTED && ops>=CUDA_CONV_MIN_OPS){
            KAIKokoroCudaEngine ce=cudaEngineOrNull();
            if(ce!=null){
                try{
                    KAIKokoroCudaEngine.Run gr=ce.conv1d(x,w,bias,out,inPerGroup,k,stride,pad,dilation,groups);
                    GateStats gs=compare(y,gr.output());
                    double speed=gr.wallNs()>0?cpuNs/(double)gr.wallNs():0.0;
                    boolean promote=gs.pass && speed>=CUDA_MIN_SPEEDUP;
                    CUDA_CONV_ROUTES.put(geometry,promote?GpuRoute.GPU:GpuRoute.CPU);
                    KAIKokoroProfiler.cudaGate(promote);
                    KAIKokoroLog.out("[KAI-KOKORO-CUDA-GATE]","op=conv1d geometry="+geometry+
                            " maxAbs="+gs.maxAbs+" maxRef="+gs.maxRef+" tol="+gs.tol+
                            " cpu.ms="+fmtMs(cpuNs)+" gpu.ms="+fmtMs(gr.wallNs())+
                            " h2d.ms="+fmtMs(gr.h2dNs())+" kernel.ms="+fmtMs(gr.kernelNs())+" d2h.ms="+fmtMs(gr.d2hNs())+
                            " speedup="+String.format(java.util.Locale.ROOT,"%.3f",speed)+"x route="+(promote?"GPU":"CPU"));
                }catch(Throwable ex){
                    CUDA_CONV_ROUTES.put(geometry,GpuRoute.CPU);KAIKokoroProfiler.cudaGate(false);
                    KAIKokoroLog.out("[KAI-KOKORO-CUDA-GATE]","op=conv1d geometry="+geometry+" route=CPU reason="+ex);
                }
            }
        }
        long ns=System.nanoTime()-st;
        KAIKokoroProfiler.op("conv1d",ns);
        KAIKokoroProfiler.convGeometry(geometry,ns,vector);
        return y;
    }
    static float[][] conv1dScalar(float[][]x,float[]w,int out,int inPerGroup,int k,float[]bias,int stride,int pad,int dilation,int groups){
        validateConv1d(x,w,out,inPerGroup,k,bias,groups);
        int T=x[0].length;int outT=(T+2*pad-dilation*(k-1)-1)/stride+1;float[][]y=new float[out][Math.max(0,outT)];int outPerGroup=out/groups;
        long ops=(long)out*Math.max(0,outT)*inPerGroup*k;
        if(useParallelConv(out,ops))parallelOutputs(out,ops,o -> conv1dScalarOutput(x,w,y,o,inPerGroup,k,bias,stride,pad,dilation,outPerGroup,T,outT));
        else for(int o=0;o<out;o++)conv1dScalarOutput(x,w,y,o,inPerGroup,k,bias,stride,pad,dilation,outPerGroup,T,outT);
        return y;
    }
    private static void conv1dScalarOutput(float[][]x,float[]w,float[][]y,int o,int inPerGroup,int k,float[]bias,int stride,int pad,int dilation,int outPerGroup,int T,int outT){
        int g=o/outPerGroup,in0=g*inPerGroup;float[]yr=y[o];
        for(int tt=0;tt<outT;tt++){double sum=bias==null?0:bias[o];for(int ic=0;ic<inPerGroup;ic++){int wc=(o*inPerGroup+ic)*k;float[]xr=x[in0+ic];for(int q=0;q<k;q++){int ix=tt*stride-pad+q*dilation;if(ix>=0&&ix<T)sum+=(double)xr[ix]*w[wc+q];}}yr[tt]=(float)sum;}
    }
    private static float[][] conv1dVectorTime(float[][]x,float[]w,int out,int inPerGroup,int k,float[]bias,int pad,int groups){
        return conv1dVectorTimeDilated(x,w,out,inPerGroup,k,bias,pad,1,groups);
    }
    private static float[][] conv1dVectorTimeDilated(float[][]x,float[]w,int out,int inPerGroup,int k,float[]bias,int pad,int dilation,int groups){
        validateConv1d(x,w,out,inPerGroup,k,bias,groups);
        int T=x[0].length,outT=T+2*pad-dilation*(k-1);float[][]y=new float[out][Math.max(0,outT)];int outPerGroup=out/groups;
        long ops=(long)out*Math.max(0,outT)*inPerGroup*k;
        if(useParallelConv(out,ops))parallelOutputs(out,ops,o -> conv1dVectorOutput(x,w,y,o,inPerGroup,k,bias,pad,dilation,outPerGroup,T,outT));
        else for(int o=0;o<out;o++)conv1dVectorOutput(x,w,y,o,inPerGroup,k,bias,pad,dilation,outPerGroup,T,outT);
        return y;
    }
    private static void conv1dVectorOutput(float[][]x,float[]w,float[][]y,int o,int inPerGroup,int k,float[]bias,int pad,int dilation,int outPerGroup,int T,int outT){
        float[]yr=y[o];if(bias!=null)Arrays.fill(yr,bias[o]);int g=o/outPerGroup,in0=g*inPerGroup;
        for(int ic=0;ic<inPerGroup;ic++){float[]xr=x[in0+ic];int wc=(o*inPerGroup+ic)*k;
            if(k==3 && (dilation==1||dilation==3||dilation==5)){
                conv1dVectorTap(xr,yr,w[wc],-pad,T,outT);
                conv1dVectorTap(xr,yr,w[wc+1],-pad+dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+2],-pad+2*dilation,T,outT);
            }else if(k==7){
                conv1dVectorTap(xr,yr,w[wc],-pad,T,outT);
                conv1dVectorTap(xr,yr,w[wc+1],-pad+dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+2],-pad+2*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+3],-pad+3*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+4],-pad+4*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+5],-pad+5*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+6],-pad+6*dilation,T,outT);
            }else if(k==11){
                conv1dVectorTap(xr,yr,w[wc],-pad,T,outT);
                conv1dVectorTap(xr,yr,w[wc+1],-pad+dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+2],-pad+2*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+3],-pad+3*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+4],-pad+4*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+5],-pad+5*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+6],-pad+6*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+7],-pad+7*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+8],-pad+8*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+9],-pad+9*dilation,T,outT);
                conv1dVectorTap(xr,yr,w[wc+10],-pad+10*dilation,T,outT);
            }else{
                for(int q=0;q<k;q++)conv1dVectorTap(xr,yr,w[wc+q],-pad+q*dilation,T,outT);
            }
        }
    }
    private static void conv1dVectorTap(float[]xr,float[]yr,float ww,int shift,int T,int outT){
        int t0=Math.max(0,-shift),t1=Math.min(outT,T-shift);if(t1<=t0)return;
        int vecEnd=t0+F32.loopBound(t1-t0),tt=t0;FloatVector wv=FloatVector.broadcast(F32,ww);
        for(;tt<vecEnd;tt+=F32.length()){FloatVector yv=FloatVector.fromArray(F32,yr,tt);FloatVector xv=FloatVector.fromArray(F32,xr,tt+shift);xv.fma(wv,yv).intoArray(yr,tt);}
        for(;tt<t1;tt++)yr[tt]+=xr[tt+shift]*ww;
    }
    /** Strided Conv1D fast path: vectorize contiguous kernel taps (dilation=1). */
    private static float[][] conv1dVectorKernelStrided(float[][]x,float[]w,int out,int inPerGroup,int k,float[]bias,int stride,int pad,int groups){
        validateConv1d(x,w,out,inPerGroup,k,bias,groups);
        int T=x[0].length,outT=(T+2*pad-(k-1)-1)/stride+1;float[][]y=new float[out][Math.max(0,outT)];int outPerGroup=out/groups;
        long ops=(long)out*Math.max(0,outT)*inPerGroup*k;
        if(useParallelConv(out,ops))parallelOutputs(out,ops,o -> conv1dVectorKernelStridedOutput(x,w,y,o,inPerGroup,k,bias,stride,pad,outPerGroup,T,outT));
        else for(int o=0;o<out;o++)conv1dVectorKernelStridedOutput(x,w,y,o,inPerGroup,k,bias,stride,pad,outPerGroup,T,outT);
        return y;
    }
    private static void conv1dVectorKernelStridedOutput(float[][]x,float[]w,float[][]y,int o,int inPerGroup,int k,float[]bias,int stride,int pad,int outPerGroup,int T,int outT){
        int g=o/outPerGroup,in0=g*inPerGroup;float[]yr=y[o];
        for(int tt=0;tt<outT;tt++){double sum=bias==null?0:bias[o];int base=tt*stride-pad;
            for(int ic=0;ic<inPerGroup;ic++){int wc=(o*inPerGroup+ic)*k;float[]xr=x[in0+ic];int q0=Math.max(0,-base),q1=Math.min(k,T-base);if(q1<=q0)continue;
                int n=q1-q0,upper=F32.loopBound(n),q=q0;FloatVector acc=FloatVector.zero(F32);
                for(int end=q0+upper;q<end;q+=F32.length())acc=FloatVector.fromArray(F32,xr,base+q).fma(FloatVector.fromArray(F32,w,wc+q),acc);
                sum+=acc.reduceLanes(VectorOperators.ADD);for(;q<q1;q++)sum+=(double)xr[base+q]*w[wc+q];
            }yr[tt]=(float)sum;
        }
    }
    static int maxConvThreads(){return CONV_THREADS;}
    static boolean cudaRequested(){return CUDA_REQUESTED && !Boolean.TRUE.equals(FORCE_CPU.get());}
    static boolean cpuOnly(){return Boolean.TRUE.equals(FORCE_CPU.get());}
    static <T> T withCpuOnly(Callable<T> work)throws Exception{
        Boolean previous=FORCE_CPU.get();
        FORCE_CPU.set(Boolean.TRUE);
        try{return work.call();}
        finally{if(previous==null)FORCE_CPU.remove();else FORCE_CPU.set(previous);}
    }
    static int currentConvThreadBudget(){
        Integer budget=CONV_THREAD_BUDGET.get();
        return budget==null?CONV_THREADS:Math.max(1,Math.min(CONV_THREADS,budget));
    }
    static <T> T withConvThreadBudget(int requested,Callable<T> work)throws Exception{
        Integer previous=CONV_THREAD_BUDGET.get();
        int bounded=Math.max(1,Math.min(CONV_THREADS,requested));
        CONV_THREAD_BUDGET.set(bounded);
        try{return work.call();}
        finally{if(previous==null)CONV_THREAD_BUDGET.remove();else CONV_THREAD_BUDGET.set(previous);}
    }
    private static boolean useParallelConv(int out,long ops){return currentConvThreadBudget()>1&&out>=4&&ops>=CONV_PARALLEL_MIN_OPS;}
    private static int selectConvChunks(int out,long ops){
        int max=Math.min(currentConvThreadBudget(),out);if(max<=1)return 1;
        int desired=ops>=CONV_THREADS_12_MIN_OPS?12:(ops>=CONV_THREADS_8_MIN_OPS?8:4);
        return Math.max(1,Math.min(max,desired));
    }
    private static void parallelOutputs(int out,long ops,IntConsumer body){
        int chunks=selectConvChunks(out,ops);ForkJoinTask<?>[] tasks=new ForkJoinTask<?>[chunks];
        KAIKokoroProfiler.convThreads(chunks);
        for(int c=0;c<chunks;c++){int from=c*out/chunks,to=(c+1)*out/chunks;tasks[c]=CONV_POOL.submit(() -> {for(int o=from;o<to;o++)body.accept(o);});}
        for(ForkJoinTask<?> task:tasks)task.join();
    }
    private static String convGeometryKey(int out,int inPerGroup,int k,int stride,int pad,int dilation,int groups,int T){
        return "k"+k+"_d"+dilation+"_s"+stride+"_p"+pad+"_g"+groups+"_in"+(inPerGroup*groups)+"_out"+out+"_T"+T;
    }
    private static boolean gateRealConvGeometry(String geometry,float[][]x,float[]w,float[][]fast,int out,int inPerGroup,int k,float[]bias,int stride,int pad,int dilation,int groups){
        try{
            int outT=fast.length==0?0:fast[0].length,outPerGroup=out/groups,T=x[0].length;
            int samples=Math.min(out,Math.max(1,Math.min(4,groups*2)));float maxAbs=0,maxRef=0;
            for(int si=0;si<samples;si++){int o=samples==1?0:(int)Math.round(si*(out-1.0)/(samples-1.0));int g=o/outPerGroup,in0=g*inPerGroup;float[]yr=fast[o];
                for(int tt=0;tt<outT;tt++){double sum=bias==null?0:bias[o];for(int ic=0;ic<inPerGroup;ic++){int wc=(o*inPerGroup+ic)*k;float[]xr=x[in0+ic];for(int q=0;q<k;q++){int ix=tt*stride-pad+q*dilation;if(ix>=0&&ix<T)sum+=(double)xr[ix]*w[wc+q];}}float ref=(float)sum;maxAbs=Math.max(maxAbs,Math.abs(ref-yr[tt]));maxRef=Math.max(maxRef,Math.abs(ref));}
            }
            float tol=5e-4f+maxRef*2e-5f;boolean pass=maxAbs<=tol;
            KAIKokoroLog.out("[KAI-KOKORO-CONV-GATE]","geometry="+geometry+" samples="+samples+" maxAbs="+maxAbs+" tol="+tol+" pass="+pass);
            return pass;
        }catch(Throwable ex){KAIKokoroLog.out("[KAI-KOKORO-CONV-GATE]","geometry="+geometry+" pass=false reason="+ex);return false;}
    }
    private static boolean certifyVectorFastPath(){
        try{
            int rows=3,in=37,out=11;float[][]x=new float[rows][in];float[]wd=new float[out*in],bd=new float[out];
            for(int r=0;r<rows;r++)for(int i=0;i<in;i++)x[r][i]=(float)Math.sin((r+1)*(i+3)*.017);
            for(int i=0;i<wd.length;i++)wd[i]=(float)Math.cos((i+5)*.013)*.07f;for(int i=0;i<bd.length;i++)bd[i]=(i-5)*.001f;
            KAIKokoroTensor wt=new KAIKokoroTensor("fastpath.cert.linear",new int[]{out,in},wd),bt=new KAIKokoroTensor("fastpath.cert.bias",new int[]{out},bd);
            float[][]ls=linearScalar(x,wt,bt),lv=linearVector(x,wt,bt);float maxLinear=maxAbs(ls,lv);
            double scalarDot=0;for(int i=0;i<in;i++)scalarDot+=(double)x[0][i]*wd[i];double vectorDot=dotVector(x[0],0,wd,0,in);double maxLstmDot=Math.abs(scalarDot-vectorDot);
            int cin=5,cout=7,k=3,T=43,pad=5,dilation=5;float[][]cx=new float[cin][T];float[]cw=new float[cout*cin*k],cb=new float[cout];
            for(int c=0;c<cin;c++)for(int tt=0;tt<T;tt++)cx[c][tt]=(float)Math.sin((c+2)*(tt+1)*.031);
            for(int i=0;i<cw.length;i++)cw[i]=(float)Math.cos((i+7)*.019)*.05f;for(int i=0;i<cb.length;i++)cb[i]=i*.001f;
            float[][]cs=conv1dScalar(cx,cw,cout,cin,k,cb,1,pad,dilation,1),cv=conv1dVectorTimeDilated(cx,cw,cout,cin,k,cb,pad,dilation,1);float maxConv=maxAbs(cs,cv);
            boolean pass=maxLinear<=5e-5f&&maxConv<=5e-5f&&maxLstmDot<=5e-5;
            KAIKokoroLog.out("[KAI-KOKORO-FASTPATH]","vector.requested="+VECTOR_FASTPATH_REQUESTED+" certified="+pass+" lanes="+F32.length()+" convThreadsMax="+CONV_THREADS+" perRequestBudget=true adaptiveChunks=4_8_12 parallelMinOps="+CONV_PARALLEL_MIN_OPS+" convTransposeParallelMinOps="+CONVT_PARALLEL_MIN_OPS+" linear.maxAbs="+maxLinear+" lstmDot.maxAbs="+maxLstmDot+" conv1d.d5.maxAbs="+maxConv);
            return pass;
        }catch(Throwable ex){KAIKokoroLog.out("[KAI-KOKORO-FASTPATH]","vector.requested="+VECTOR_FASTPATH_REQUESTED+" certified=false reason="+ex);return false;}
    }
    private static float maxAbs(float[][]a,float[][]b){float m=0;for(int i=0;i<a.length;i++)for(int j=0;j<a[i].length;j++)m=Math.max(m,Math.abs(a[i][j]-b[i][j]));return m;}

    private static void validateConv1d(float[][]x,float[]w,int out,int inPerGroup,int k,float[]bias,int groups){
        if(x==null||x.length==0||x[0]==null) throw new IllegalArgumentException("conv1d empty input");
        if(groups<=0||out%groups!=0) throw new IllegalArgumentException("conv1d invalid groups="+groups+" out="+out);
        int requiredIn=inPerGroup*groups;
        if(x.length<requiredIn) throw new IllegalArgumentException("conv1d input channels="+x.length+" expectedAtLeast="+requiredIn+" out="+out+" inPerGroup="+inPerGroup+" groups="+groups+" k="+k);
        long expectedW=(long)out*inPerGroup*k;
        if(w==null||w.length<expectedW) throw new IllegalArgumentException("conv1d weight elements="+(w==null?0:w.length)+" expected="+expectedW+" out="+out+" inPerGroup="+inPerGroup+" k="+k);
        if(bias!=null&&bias.length<out) throw new IllegalArgumentException("conv1d bias="+bias.length+" out="+out);
        int T=x[0].length;for(int c=0;c<requiredIn;c++) if(x[c]==null||x[c].length!=T) throw new IllegalArgumentException("conv1d jagged input channel="+c+" len="+(x[c]==null?-1:x[c].length)+" expected="+T);
    }
    static float[][] convTranspose1d(float[][]x,float[]w,int in,int outPerGroup,int k,float[]bias,int stride,int pad,int outputPadding,int dilation,int groups){
        long st=System.nanoTime();
        validateConvTranspose1d(x,w,in,outPerGroup,k,bias,groups);
        int T=x[0].length,out=outPerGroup*groups;
        String geometry=convTransposeGeometryKey(in,outPerGroup,k,stride,pad,outputPadding,dilation,groups,T);
        long ops=(long)in*T*outPerGroup*k;
        GpuRoute route=CUDA_CONVT_ROUTES.get(geometry);
        if(route==GpuRoute.GPU){
            KAIKokoroCudaEngine ce=cudaEngineOrNull();
            if(ce!=null){
                try{
                    KAIKokoroCudaEngine.Run gr=ce.convTranspose1d(x,w,bias,in,outPerGroup,k,stride,pad,outputPadding,dilation,groups);
                    long ns=System.nanoTime()-st;
                    KAIKokoroProfiler.op("convTranspose1d",ns);KAIKokoroProfiler.convTransposeGpu(gr.h2dNs(),gr.kernelNs(),gr.d2hNs());
                    KAIKokoroProfiler.convTransposeGeometryGpu(geometry,ns);
                    return gr.output();
                }catch(Throwable ex){
                    CUDA_CONVT_ROUTES.put(geometry,GpuRoute.CPU);
                    KAIKokoroLog.out("[KAI-KOKORO-CUDA]","op=convTranspose1d geometry="+geometry+" route=CPU reason=runtime-failure "+ex);
                }
            }else CUDA_CONVT_ROUTES.put(geometry,GpuRoute.CPU);
        }

        boolean parallelEligible=useParallelConvTranspose(out,ops);
        boolean parallel=false;long cpuNs;
        float[][]y;
        if(parallelEligible){
            long c0=System.nanoTime();y=convTranspose1dParallel(x,w,in,outPerGroup,k,bias,stride,pad,outputPadding,dilation,groups);cpuNs=System.nanoTime()-c0;
            Boolean gated=CONVT_GEOMETRY_GATE.get(geometry);
            if(gated==null){
                gated=gateRealConvTransposeGeometry(geometry,x,w,y,in,outPerGroup,k,bias,stride,pad,outputPadding,dilation,groups);
                CONVT_GEOMETRY_GATE.put(geometry,gated);
            }
            if(gated){parallel=true;KAIKokoroProfiler.convTransposeParallel();}
            else {c0=System.nanoTime();y=convTranspose1dScalar(x,w,in,outPerGroup,k,bias,stride,pad,outputPadding,dilation,groups);cpuNs=System.nanoTime()-c0;KAIKokoroProfiler.convTransposeScalar();}
        }else{
            long c0=System.nanoTime();y=convTranspose1dScalar(x,w,in,outPerGroup,k,bias,stride,pad,outputPadding,dilation,groups);cpuNs=System.nanoTime()-c0;
            KAIKokoroProfiler.convTransposeScalar();
        }
        if(route==null && CUDA_REQUESTED && ops>=CUDA_CONV_MIN_OPS){
            KAIKokoroCudaEngine ce=cudaEngineOrNull();
            if(ce!=null){
                try{
                    KAIKokoroCudaEngine.Run gr=ce.convTranspose1d(x,w,bias,in,outPerGroup,k,stride,pad,outputPadding,dilation,groups);
                    GateStats gs=compare(y,gr.output());double speed=gr.wallNs()>0?cpuNs/(double)gr.wallNs():0.0;
                    boolean promote=gs.pass && speed>=CUDA_MIN_SPEEDUP;
                    CUDA_CONVT_ROUTES.put(geometry,promote?GpuRoute.GPU:GpuRoute.CPU);KAIKokoroProfiler.cudaGate(promote);
                    KAIKokoroLog.out("[KAI-KOKORO-CUDA-GATE]","op=convTranspose1d geometry="+geometry+
                            " maxAbs="+gs.maxAbs+" maxRef="+gs.maxRef+" tol="+gs.tol+
                            " cpu.ms="+fmtMs(cpuNs)+" gpu.ms="+fmtMs(gr.wallNs())+
                            " h2d.ms="+fmtMs(gr.h2dNs())+" kernel.ms="+fmtMs(gr.kernelNs())+" d2h.ms="+fmtMs(gr.d2hNs())+
                            " speedup="+String.format(java.util.Locale.ROOT,"%.3f",speed)+"x route="+(promote?"GPU":"CPU"));
                }catch(Throwable ex){CUDA_CONVT_ROUTES.put(geometry,GpuRoute.CPU);KAIKokoroProfiler.cudaGate(false);KAIKokoroLog.out("[KAI-KOKORO-CUDA-GATE]","op=convTranspose1d geometry="+geometry+" route=CPU reason="+ex);}
            }
        }
        long ns=System.nanoTime()-st;
        KAIKokoroProfiler.op("convTranspose1d",ns);
        KAIKokoroProfiler.convTransposeGeometry(geometry,ns,parallel);
        return y;
    }
    static float[][] convTranspose1dScalar(float[][]x,float[]w,int in,int outPerGroup,int k,float[]bias,int stride,int pad,int outputPadding,int dilation,int groups){
        validateConvTranspose1d(x,w,in,outPerGroup,k,bias,groups);
        int T=x[0].length,out=outPerGroup*groups;int outT=(T-1)*stride-2*pad+dilation*(k-1)+outputPadding+1;
        float[][]y=new float[out][Math.max(0,outT)];if(bias!=null)for(int o=0;o<out;o++)Arrays.fill(y[o],bias[o]);int inPerGroup=in/groups;
        for(int ic=0;ic<in;ic++){int g=ic/inPerGroup;int o0=g*outPerGroup;for(int tt=0;tt<T;tt++){float xv=x[ic][tt];for(int oc=0;oc<outPerGroup;oc++){int wb=(ic*outPerGroup+oc)*k;float[]yr=y[o0+oc];for(int q=0;q<k;q++){int ot=tt*stride-pad+q*dilation;if(ot>=0&&ot<outT)yr[ot]+=xv*w[wb+q];}}}}
        return y;
    }

    /**
     * ConvTranspose1D fast path. Work is partitioned by disjoint output-channel
     * ranges, while each output channel preserves the exact scalar accumulation
     * order (input-channel -> time -> kernel tap). This avoids races and keeps
     * the CPU_REFERENCE result as the numerical authority.
     */
    static float[][] convTranspose1dParallel(float[][]x,float[]w,int in,int outPerGroup,int k,float[]bias,int stride,int pad,int outputPadding,int dilation,int groups){
        validateConvTranspose1d(x,w,in,outPerGroup,k,bias,groups);
        int T=x[0].length,out=outPerGroup*groups;int outT=(T-1)*stride-2*pad+dilation*(k-1)+outputPadding+1;
        float[][]y=new float[out][Math.max(0,outT)];if(bias!=null)for(int o=0;o<out;o++)Arrays.fill(y[o],bias[o]);
        int chunks=Math.min(currentConvThreadBudget(),out);ForkJoinTask<?>[]tasks=new ForkJoinTask<?>[chunks];
        for(int c=0;c<chunks;c++){int from=c*out/chunks,to=(c+1)*out/chunks;tasks[c]=CONV_POOL.submit(() -> convTransposeRange(x,w,y,in,outPerGroup,k,stride,pad,dilation,groups,T,outT,from,to));}
        for(ForkJoinTask<?>task:tasks)task.join();
        return y;
    }

    private static void convTransposeRange(float[][]x,float[]w,float[][]y,int in,int outPerGroup,int k,int stride,int pad,int dilation,int groups,int T,int outT,int outFrom,int outTo){
        int inPerGroup=in/groups;
        for(int ic=0;ic<in;ic++){
            int g=ic/inPerGroup,o0=g*outPerGroup;
            int localFrom=Math.max(0,outFrom-o0),localTo=Math.min(outPerGroup,outTo-o0);
            if(localFrom>=localTo)continue;
            float[]xr=x[ic];
            for(int tt=0;tt<T;tt++){
                float xv=xr[tt];
                for(int oc=localFrom;oc<localTo;oc++){
                    int wb=(ic*outPerGroup+oc)*k;float[]yr=y[o0+oc];
                    for(int q=0;q<k;q++){int ot=tt*stride-pad+q*dilation;if(ot>=0&&ot<outT)yr[ot]+=xv*w[wb+q];}
                }
            }
        }
    }

    private static boolean useParallelConvTranspose(int out,long ops){int budget=currentConvThreadBudget();return budget>1&&out>=budget*2&&ops>=CONVT_PARALLEL_MIN_OPS;}
    private static String convTransposeGeometryKey(int in,int outPerGroup,int k,int stride,int pad,int outputPadding,int dilation,int groups,int T){
        return "k"+k+"_d"+dilation+"_s"+stride+"_p"+pad+"_op"+outputPadding+"_g"+groups+"_in"+in+"_out"+(outPerGroup*groups)+"_T"+T;
    }
    private static boolean gateRealConvTransposeGeometry(String geometry,float[][]x,float[]w,float[][]fast,int in,int outPerGroup,int k,float[]bias,int stride,int pad,int outputPadding,int dilation,int groups){
        try{
            int T=x[0].length,out=outPerGroup*groups,outT=fast.length==0?0:fast[0].length,inPerGroup=in/groups;
            int samples=Math.min(out,2);float maxAbs=0,maxRef=0;
            for(int si=0;si<samples;si++){
                int o=samples==1?0:(int)Math.round(si*(out-1.0)/(samples-1.0));int g=o/outPerGroup,localOc=o-g*outPerGroup;float[]ref=new float[outT];if(bias!=null)Arrays.fill(ref,bias[o]);
                int ic0=g*inPerGroup,ic1=ic0+inPerGroup;
                for(int ic=ic0;ic<ic1;ic++){float[]xr=x[ic];int wb=(ic*outPerGroup+localOc)*k;for(int tt=0;tt<T;tt++){float xv=xr[tt];for(int q=0;q<k;q++){int ot=tt*stride-pad+q*dilation;if(ot>=0&&ot<outT)ref[ot]+=xv*w[wb+q];}}}
                for(int tt=0;tt<outT;tt++){maxAbs=Math.max(maxAbs,Math.abs(ref[tt]-fast[o][tt]));maxRef=Math.max(maxRef,Math.abs(ref[tt]));}
            }
            float tol=5e-6f+maxRef*2e-6f;boolean pass=maxAbs<=tol;
            KAIKokoroLog.out("[KAI-KOKORO-CONVT-GATE]","geometry="+geometry+" samples="+samples+" maxAbs="+maxAbs+" tol="+tol+" pass="+pass);
            return pass;
        }catch(Throwable ex){KAIKokoroLog.out("[KAI-KOKORO-CONVT-GATE]","geometry="+geometry+" pass=false reason="+ex);return false;}
    }
    private static void validateConvTranspose1d(float[][]x,float[]w,int in,int outPerGroup,int k,float[]bias,int groups){
        if(x==null||x.length<in||in<=0||x[0]==null)throw new IllegalArgumentException("convTranspose1d invalid input channels="+(x==null?-1:x.length)+" in="+in);
        if(groups<=0||in%groups!=0||outPerGroup<=0)throw new IllegalArgumentException("convTranspose1d invalid groups="+groups+" in="+in+" outPerGroup="+outPerGroup);
        long expected=(long)in*outPerGroup*k;if(w==null||w.length<expected)throw new IllegalArgumentException("convTranspose1d weight elements="+(w==null?0:w.length)+" expected="+expected);
        int out=outPerGroup*groups;if(bias!=null&&bias.length<out)throw new IllegalArgumentException("convTranspose1d bias="+bias.length+" out="+out);
        int T=x[0].length;for(int c=0;c<in;c++)if(x[c]==null||x[c].length!=T)throw new IllegalArgumentException("convTranspose1d jagged input channel="+c);
    }
    private record GateStats(float maxAbs,float maxRef,float tol,boolean pass){}
    private static GateStats compare(float[][] ref,float[][] got){
        if(ref==null||got==null||ref.length!=got.length)return new GateStats(Float.POSITIVE_INFINITY,0,0,false);
        float maxAbs=0,maxRef=0;for(int c=0;c<ref.length;c++){if(ref[c].length!=got[c].length)return new GateStats(Float.POSITIVE_INFINITY,0,0,false);for(int i=0;i<ref[c].length;i++){float a=ref[c][i],b=got[c][i];if(!Float.isFinite(a)||!Float.isFinite(b))return new GateStats(Float.POSITIVE_INFINITY,maxRef,0,false);maxAbs=Math.max(maxAbs,Math.abs(a-b));maxRef=Math.max(maxRef,Math.abs(a));}}
        float tol=2e-4f+maxRef*2e-5f;return new GateStats(maxAbs,maxRef,tol,maxAbs<=tol);
    }
    private static String fmtMs(long ns){return String.format(java.util.Locale.ROOT,"%.3f",ns/1_000_000.0);}
    private static KAIKokoroCudaEngine cudaEngineOrNull(){
        if(!CUDA_REQUESTED || Boolean.TRUE.equals(FORCE_CPU.get()))return null;KAIKokoroCudaEngine e=CUDA_ENGINE;if(e!=null)return e;if(CUDA_INIT_ATTEMPTED)return null;
        synchronized(CUDA_LOCK){if(CUDA_ENGINE!=null)return CUDA_ENGINE;if(CUDA_INIT_ATTEMPTED)return null;CUDA_INIT_ATTEMPTED=true;try{CUDA_ENGINE=new KAIKokoroCudaEngine();return CUDA_ENGINE;}catch(Throwable ex){KAIKokoroLog.out("[KAI-KOKORO-CUDA]","DISABLED reason="+ex);return null;}}
    }
    static String cudaStatus(){KAIKokoroCudaEngine e=CUDA_ENGINE;return !CUDA_REQUESTED?"DISABLED_BY_PROPERTY":(e!=null?"READY device="+e.deviceName()+" driver="+e.driverVersion()+" residentMiB="+String.format(java.util.Locale.ROOT,"%.1f",e.residentBytes()/1048576.0):CUDA_INIT_ATTEMPTED?"UNAVAILABLE":"PENDING_LAZY_INIT");}

    static void resetCudaState(){
        synchronized(CUDA_LOCK){KAIKokoroCudaEngine e=CUDA_ENGINE;CUDA_ENGINE=null;CUDA_INIT_ATTEMPTED=false;CUDA_CONV_ROUTES.clear();CUDA_CONVT_ROUTES.clear();if(e!=null)try{e.close();}catch(Throwable ignored){}}
    }
    static boolean cudaStateReleased(){
        synchronized(CUDA_LOCK){return CUDA_ENGINE==null&&!CUDA_INIT_ATTEMPTED&&CUDA_CONV_ROUTES.isEmpty()&&CUDA_CONVT_ROUTES.isEmpty();}
    }

    /** Resolve the physical weight tensor independently of PyTorch WeightNorm layout.
     * Precedence matches Kokoro inference: direct weight, modern parametrization v, legacy weight_v. */
    static KAIKokoroTensor findWeightTensor(Map<String,KAIKokoroTensor> ts,String prefix){
        KAIKokoroTensor v=ts.get(prefix+".weight");
        if(v!=null)return v;
        v=ts.get(prefix+".parametrizations.weight.original1");
        if(v!=null)return v;
        return ts.get(prefix+".weight_v");
    }
    static KAIKokoroTensor weightTensor(Map<String,KAIKokoroTensor> ts,String prefix){
        KAIKokoroTensor v=findWeightTensor(ts,prefix);
        if(v==null)throw new IllegalArgumentException("Missing Kokoro weight tensor aliases: "+prefix+".(weight|parametrizations.weight.original1|weight_v)");
        return v;
    }
    static boolean hasWeight(Map<String,KAIKokoroTensor> ts,String prefix){return findWeightTensor(ts,prefix)!=null;}
    static float[] effectiveWeight(Map<String,KAIKokoroTensor>ts,String prefix){
        KAIKokoroTensor direct=ts.get(prefix+".weight");if(direct!=null)return direct.data();
        Map<String,float[]> byPrefix;
        synchronized(EFFECTIVE_WEIGHT_CACHE){byPrefix=EFFECTIVE_WEIGHT_CACHE.computeIfAbsent(ts,k->new LinkedHashMap<>());float[]cached=byPrefix.get(prefix);if(cached!=null){KAIKokoroProfiler.weightNormHit();return cached;}}
        long st=System.nanoTime();
        KAIKokoroTensor g=ts.get(prefix+".parametrizations.weight.original0"),v=ts.get(prefix+".parametrizations.weight.original1");
        if(g==null||v==null){g=ts.get(prefix+".weight_g");v=ts.get(prefix+".weight_v");}
        if(g==null||v==null)throw new IllegalArgumentException("Missing Kokoro weight/weight-norm tensors: "+prefix);
        float[]vd=v.data(),gd=g.data(),weight=new float[vd.length];int first=v.dim(0),slice=vd.length/first;for(int a=0;a<first;a++){double ss=0;int base=a*slice;for(int i=0;i<slice;i++){double z=vd[base+i];ss+=z*z;}double scale=gd[Math.min(a,gd.length-1)]/Math.sqrt(ss+1e-12);for(int i=0;i<slice;i++)weight[base+i]=(float)(vd[base+i]*scale);}
        synchronized(EFFECTIVE_WEIGHT_CACHE){EFFECTIVE_WEIGHT_CACHE.get(ts).put(prefix,weight);}
        KAIKokoroProfiler.weightNormMiss();KAIKokoroProfiler.op("weightNorm.materialize",System.nanoTime()-st);
        return weight;
    }
    static int precomputeEffectiveWeights(Map<String,KAIKokoroTensor> ts){
        long st=System.nanoTime();java.util.LinkedHashSet<String> prefixes=new java.util.LinkedHashSet<>();
        for(String key:ts.keySet()){
            if(key.endsWith(".parametrizations.weight.original1"))prefixes.add(key.substring(0,key.length()-".parametrizations.weight.original1".length()));
            else if(key.endsWith(".weight_v"))prefixes.add(key.substring(0,key.length()-".weight_v".length()));
        }
        int materialized=0;for(String p:prefixes){if(ts.containsKey(p+".weight"))continue;effectiveWeight(ts,p);materialized++;}
        KAIKokoroLog.out("[KAI-KOKORO-WEIGHTNORM]","precomputed="+materialized+" ms="+String.format(java.util.Locale.ROOT,"%.3f",(System.nanoTime()-st)/1_000_000.0)+" policy=LOAD_TIME_IMMUTABLE_CACHE_V6.32.0");
        return materialized;
    }
    static long effectiveWeightCacheBytes(Map<String,KAIKokoroTensor> ts){
        synchronized(EFFECTIVE_WEIGHT_CACHE){
            Map<String,float[]> byPrefix=EFFECTIVE_WEIGHT_CACHE.get(ts);
            if(byPrefix==null||byPrefix.isEmpty())return 0L;
            long total=0L;
            for(float[] v:byPrefix.values()){
                if(v==null)continue;
                long bytes=(long)v.length*4L;
                total=Long.MAX_VALUE-total<bytes?Long.MAX_VALUE:total+bytes;
            }
            return total;
        }
    }
    static void clearEffectiveWeightCache(Map<String,KAIKokoroTensor> ts){synchronized(EFFECTIVE_WEIGHT_CACHE){EFFECTIVE_WEIGHT_CACHE.remove(ts);}}
    static float[][] conv(Map<String,KAIKokoroTensor>ts,String prefix,float[][]x,int stride,int pad,int dilation,int groups){KAIKokoroTensor v=weightTensor(ts,prefix);float[]w=effectiveWeight(ts,prefix);KAIKokoroTensor b=ts.get(prefix+".bias");return conv1d(x,w,v.dim(0),v.dim(1),v.dim(2),b==null?null:b.data(),stride,pad,dilation,groups);}
    static float[][] convT(Map<String,KAIKokoroTensor>ts,String prefix,float[][]x,int stride,int pad,int outPad,int dilation,int groups){KAIKokoroTensor v=weightTensor(ts,prefix);float[]w=effectiveWeight(ts,prefix);KAIKokoroTensor b=ts.get(prefix+".bias");return convTranspose1d(x,w,v.dim(0),v.dim(1),v.dim(2),b==null?null:b.data(),stride,pad,outPad,dilation,groups);}

    static float[][] instanceNorm(float[][]x,KAIKokoroTensor weight,KAIKokoroTensor bias){float[][]y=new float[x.length][x[0].length];for(int c=0;c<x.length;c++){double m=0;for(float v:x[c])m+=v;m/=x[c].length;double vv=0;for(float v:x[c]){double d=v-m;vv+=d*d;}vv/=x[c].length;double inv=1/Math.sqrt(vv+1e-5);float g=weight==null?1:weight.data()[c],b=bias==null?0:bias.data()[c];for(int t=0;t<x[c].length;t++)y[c][t]=(float)(((x[c][t]-m)*inv)*g+b);}return y;}
    static float[][] adain(Map<String,KAIKokoroTensor>ts,String prefix,float[][]x,float[]style){float[][]n=instanceNorm(x,ts.get(prefix+".norm.weight"),ts.get(prefix+".norm.bias"));float[][]sv={style};float[][]h=linear(sv,req(ts,prefix+".fc.weight"),req(ts,prefix+".fc.bias"));int C=x.length;for(int c=0;c<C;c++){float gamma=h[0][c],beta=h[0][C+c];for(int t=0;t<n[c].length;t++)n[c][t]=(1+gamma)*n[c][t]+beta;}return n;}
    static float[][] adaLayerNorm(Map<String,KAIKokoroTensor>ts,String prefix,float[][] tokenMajor,float[]style){float[][]n=layerNorm(tokenMajor,null,null,1e-5);float[][]h=linear(new float[][]{style},req(ts,prefix+".fc.weight"),req(ts,prefix+".fc.bias"));int C=tokenMajor[0].length;for(int t=0;t<n.length;t++)for(int c=0;c<C;c++)n[t][c]=(1+h[0][c])*n[t][c]+h[0][C+c];return n;}
    static float[][] nearest2(float[][]x){float[][]y=new float[x.length][x[0].length*2];for(int c=0;c<x.length;c++)for(int t=0;t<x[c].length;t++){y[c][2*t]=x[c][t];y[c][2*t+1]=x[c][t];}return y;}
    static float[][] add(float[][]a,float[][]b,float scale){int C=Math.min(a.length,b.length),T=Math.min(a[0].length,b[0].length);float[][]y=new float[C][T];for(int c=0;c<C;c++)for(int t=0;t<T;t++)y[c][t]=(a[c][t]+b[c][t])*scale;return y;}
    static float[][] leaky(float[][]x,float a){float[][]y=new float[x.length][x[0].length];for(int c=0;c<x.length;c++)for(int t=0;t<x[c].length;t++)y[c][t]=leaky(x[c][t],a);return y;}
    static float[][] snake(float[][]x,float[]alpha){float[][]y=new float[x.length][x[0].length];for(int c=0;c<x.length;c++){float a=Math.max(1e-6f,alpha[Math.min(c,alpha.length-1)]);for(int t=0;t<x[c].length;t++){float v=x[c][t];double sn=Math.sin(a*v);y[c][t]=(float)(v+sn*sn/a);}}return y;}
    static KAIKokoroTensor req(Map<String,KAIKokoroTensor>m,String k){KAIKokoroTensor t=m.get(k);if(t==null)throw new IllegalArgumentException("Missing Kokoro tensor: "+k);return t;}
}
