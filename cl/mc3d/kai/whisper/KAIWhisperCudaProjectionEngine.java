package cl.mc3d.kai.whisper;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import java.util.IdentityHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * V6.32.0 practical Whisper bridge: legacy Q4_2/F16 tensors are expanded once
 * to F32, uploaded once, then reused by Phoenix's certified F32 batch GEMM.
 * This deliberately favors correctness and integration speed over VRAM density.
 */
public final class KAIWhisperCudaProjectionEngine implements KAIWhisperProjectionEngine {
    private final PhoenixCudaF32MatVec cuda;
    private final Map<KAIWhisperTensor,PhoenixCudaBuffer> resident = new IdentityHashMap<>();
    private long residentBytes;
    private long projections;
    private long vectors;
    private long uploadNanos;
    private long kernelNanos;
    private boolean closed;

    public KAIWhisperCudaProjectionEngine() {
        this.cuda = PhoenixCudaF32MatVec.open();
        System.out.println("[KAI-WHISPER-CUDA] READY device=" + cuda.deviceName()
                + " driver=" + cuda.driverVersion()
                + " policy=Q4_2_DEQUANTIZE_ONCE_F32_RESIDENT_BATCH_GEMM");
    }

    @Override public float[] linear(float[] x, KAIWhisperTensor w, KAIWhisperTensor b) {
        float[][] y=linear(new float[][]{x},w,b);
        return y[0];
    }

    @Override public float[][] linear(float[][] x, KAIWhisperTensor w, KAIWhisperTensor b) {
        if (closed) throw new IllegalStateException("Whisper CUDA projection engine closed");
        int batch=x.length;
        if(batch==0) return new float[0][Math.toIntExact(w.rows())];
        int in=w.contiguousElements(), out=Math.toIntExact(w.rows());
        float[] flat=new float[Math.multiplyExact(batch,in)];
        for(int r=0;r<batch;r++) {
            if(x[r].length!=in) throw new IllegalArgumentException("projection input shape tensor="+w.name);
            System.arraycopy(x[r],0,flat,r*in,in);
        }
        PhoenixCudaBuffer matrix=resident(w);
        long t0=System.nanoTime();
        try(PhoenixCudaBuffer input=cuda.upload(flat);
            PhoenixCudaBuffer output=cuda.allocateFloats(Math.multiplyExact(batch,out))) {
            cuda.matvecF32BatchWarp(matrix,out,in,batch,input,output);
            float[] fo=cuda.download(output,Math.multiplyExact(batch,out));
            long t1=System.nanoTime();
            kernelNanos += t1-t0;
            projections++;
            vectors += batch;
            float[] bias=b==null?null:b.readAllF32();
            float[][] y=new float[batch][out];
            for(int r=0;r<batch;r++) {
                int base=r*out;
                for(int o=0;o<out;o++) y[r][o]=fo[base+o]+(bias==null?0f:bias[o]);
            }
            return y;
        }
    }

    private PhoenixCudaBuffer resident(KAIWhisperTensor t) {
        PhoenixCudaBuffer cached=resident.get(t);
        if(cached!=null && cached.resident()) return cached;
        long t0=System.nanoTime();
        float[] f=t.readAllF32();
        PhoenixCudaBuffer b=cuda.upload(f);
        long t1=System.nanoTime();
        resident.put(t,b);
        residentBytes += b.byteSize();
        uploadNanos += t1-t0;
        System.out.printf(Locale.ROOT,
                "[KAI-WHISPER-CUDA] weight.resident name=%s source=%s shape=%dx%d f32MiB=%.3f totalMiB=%.3f upload.ms=%.3f%n",
                t.name,t.type,Math.toIntExact(t.rows()),t.contiguousElements(),b.byteSize()/1048576.0,
                residentBytes/1048576.0,(t1-t0)/1e6);
        return b;
    }

    @Override public String backend() { return "CUDA_F32_RESIDENT_FROM_Q4_2"; }
    @Override public PhoenixCudaF32MatVec cudaPeerOrNull() { return closed?null:cuda; }
    @Override public String metrics() {
        return String.format(Locale.ROOT,"backend=%s residentTensors=%d residentMiB=%.1f projections=%d vectors=%d weightUpload.ms=%.1f projectionWall.ms=%.1f",
                backend(),resident.size(),residentBytes/1048576.0,projections,vectors,uploadNanos/1e6,kernelNanos/1e6);
    }

    @Override public void close() {
        if(closed) return;
        closed=true;
        for(PhoenixCudaBuffer b:resident.values()) try{b.close();}catch(Throwable ignored){}
        resident.clear();
        cuda.close();
    }
}
