package cl.mc3d.kai.kokoro;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * V6.36.0 legacy hybrid CUDA bridge retained for diagnostics/compatibility.
 *
 * Weights/biases are uploaded once and kept resident. Activations cross the
 * host/device boundary per primitive in this first GPU iteration so CPU remains
 * the numerical/performance authority and every real geometry can be gated.
 */
final class KAIKokoroCudaEngine implements AutoCloseable {
    record Run(float[][] output,long wallNs,long h2dNs,long kernelNs,long d2hNs) {}

    private final PhoenixCudaF32MatVec cuda;
    private final Map<float[],PhoenixCudaBuffer> resident = Collections.synchronizedMap(new IdentityHashMap<>());
    private long residentBytes;
    private long weightUploads;
    private volatile boolean closed;

    KAIKokoroCudaEngine() {
        cuda=PhoenixCudaF32MatVec.open();
        KAIKokoroLog.out("[KAI-KOKORO-CUDA]","READY device="+cuda.deviceName()+" driver="+cuda.driverVersion()+
                " policy=F32_RESIDENT_WEIGHTS_HOST_ACTIVATION_BOUNDARY_SERIAL_CUDA_LANE_V6.36.0");
    }

    String deviceName(){return cuda.deviceName();}
    int driverVersion(){return cuda.driverVersion();}
    synchronized long residentBytes(){return residentBytes;}
    synchronized long weightUploads(){return weightUploads;}

    synchronized Run conv1d(float[][] x,float[] w,float[] bias,int out,int inPerGroup,int k,int stride,int pad,int dilation,int groups){
        ensureOpen();
        int in=x.length,T=x[0].length;
        int outT=(T+2*pad-dilation*(k-1)-1)/stride+1;
        if(outT<=0) return new Run(new float[out][0],0,0,0,0);
        long prep0=System.nanoTime();
        float[] flat=flatten(x);
        long prepNs=System.nanoTime()-prep0;
        PhoenixCudaBuffer rw=resident(w),rb=bias==null?null:resident(bias);
        long t0=System.nanoTime();
        try(PhoenixCudaBuffer dx=cuda.upload(flat);
            PhoenixCudaBuffer dy=cuda.allocateFloats(Math.multiplyExact(out,outT))){
            long t1=System.nanoTime();
            cuda.kokoroConv1dF32(dx,rw,rb,dy,in,out,inPerGroup,k,T,outT,stride,pad,dilation,groups);
            long t2=System.nanoTime();
            float[] fy=cuda.download(dy,Math.multiplyExact(out,outT));
            long t3=System.nanoTime();
            long un0=System.nanoTime();float[][] yy=unflatten(fy,out,outT);long unNs=System.nanoTime()-un0;
            return new Run(yy,prepNs+(t3-t0)+unNs,t1-t0,t2-t1,t3-t2);
        }
    }

    synchronized Run convTranspose1d(float[][] x,float[] w,float[] bias,int in,int outPerGroup,int k,int stride,int pad,int outputPadding,int dilation,int groups){
        ensureOpen();
        int T=x[0].length,out=outPerGroup*groups;
        int outT=(T-1)*stride-2*pad+dilation*(k-1)+outputPadding+1;
        if(outT<=0) return new Run(new float[out][0],0,0,0,0);
        long prep0=System.nanoTime();
        float[] flat=flatten(x);
        long prepNs=System.nanoTime()-prep0;
        PhoenixCudaBuffer rw=resident(w),rb=bias==null?null:resident(bias);
        long t0=System.nanoTime();
        try(PhoenixCudaBuffer dx=cuda.upload(flat);
            PhoenixCudaBuffer dy=cuda.allocateFloats(Math.multiplyExact(out,outT))){
            long t1=System.nanoTime();
            cuda.kokoroConvTranspose1dF32(dx,rw,rb,dy,in,outPerGroup,k,T,outT,stride,pad,dilation,groups);
            long t2=System.nanoTime();
            float[] fy=cuda.download(dy,Math.multiplyExact(out,outT));
            long t3=System.nanoTime();
            long un0=System.nanoTime();float[][] yy=unflatten(fy,out,outT);long unNs=System.nanoTime()-un0;
            return new Run(yy,prepNs+(t3-t0)+unNs,t1-t0,t2-t1,t3-t2);
        }
    }

    private PhoenixCudaBuffer resident(float[] values){
        PhoenixCudaBuffer b=resident.get(values);
        if(b!=null&&b.resident())return b;
        long st=System.nanoTime();
        b=cuda.upload(values);
        resident.put(values,b);
        residentBytes+=b.byteSize();
        weightUploads++;
        KAIKokoroLog.out("[KAI-KOKORO-CUDA]",String.format(Locale.ROOT,
                "resident.upload floats=%d MiB=%.3f totalMiB=%.3f ms=%.3f",
                values.length,b.byteSize()/1048576.0,residentBytes/1048576.0,(System.nanoTime()-st)/1e6));
        return b;
    }

    private static float[] flatten(float[][] x){
        int c=x.length,t=x[0].length;float[] f=new float[Math.multiplyExact(c,t)];
        for(int i=0;i<c;i++)System.arraycopy(x[i],0,f,i*t,t);
        return f;
    }
    private static float[][] unflatten(float[] f,int c,int t){
        float[][] x=new float[c][t];for(int i=0;i<c;i++)System.arraycopy(f,i*t,x[i],0,t);return x;
    }
    private void ensureOpen(){if(closed)throw new IllegalStateException("Kokoro CUDA engine closed");}
    @Override public synchronized void close(){
        if(closed)return;closed=true;
        synchronized(resident){for(PhoenixCudaBuffer b:resident.values())try{b.close();}catch(Throwable ignored){}resident.clear();}
        cuda.close();
    }
}
