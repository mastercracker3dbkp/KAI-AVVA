package cl.mc3d.kai.kokoro;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Lightweight per-synthesis profiler for the Kokoro Java path. */
final class KAIKokoroProfiler {
    private KAIKokoroProfiler() {}

    private static final boolean ENABLED = Boolean.parseBoolean(System.getProperty("kai.kokoro.profile", "true"));
    private static final ThreadLocal<Stats> CURRENT = new ThreadLocal<>();

    static final class Stats {
        final long startedNs = System.nanoTime();
        final LinkedHashMap<String,Long> stageNs = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> opNs = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> opCalls = new LinkedHashMap<>();
        long weightNormHits;
        long weightNormMisses;
        long linearVectorCalls;
        long linearScalarCalls;
        long convVectorCalls;
        long convScalarCalls;
        long convTransposeParallelCalls;
        long convTransposeScalarCalls;
        long lstmVectorCalls;
        long lstmScalarCalls;
        long convThreads4Calls;
        long convThreads8Calls;
        long convThreads12Calls;
        long convThreadsOtherCalls;
        long convGpuCalls;
        long convTransposeGpuCalls;
        long cudaGateGpu;
        long cudaGateCpu;
        long cudaH2dNs;
        long cudaKernelNs;
        long cudaD2hNs;
        final LinkedHashMap<String,Long> convGeometryNs = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> convGeometryCalls = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> convGeometryVector = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> convGeometryScalar = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> convGeometryGpu = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> convTransposeGeometryNs = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> convTransposeGeometryCalls = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> convTransposeGeometryParallel = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> convTransposeGeometryScalar = new LinkedHashMap<>();
        final LinkedHashMap<String,Long> convTransposeGeometryGpu = new LinkedHashMap<>();
    }

    static Stats begin() {
        if (!ENABLED) return null;
        Stats s = new Stats();
        CURRENT.set(s);
        return s;
    }

    static Stats current() { return ENABLED ? CURRENT.get() : null; }

    /** Re-attaches a previously created per-synthesis profile on another pipeline thread. */
    static void attach(Stats stats) {
        if (!ENABLED) return;
        if (stats == null) CURRENT.remove(); else CURRENT.set(stats);
    }

    static void end() { if (ENABLED) CURRENT.remove(); }

    static void stage(String name,long ns) {
        Stats s=current(); if(s==null)return;
        s.stageNs.merge(name,ns,Long::sum);
    }

    static void op(String name,long ns) {
        Stats s=current(); if(s==null)return;
        s.opNs.merge(name,ns,Long::sum);
        s.opCalls.merge(name,1L,Long::sum);
    }

    static void weightNormHit(){Stats s=current();if(s!=null)s.weightNormHits++;}
    static void weightNormMiss(){Stats s=current();if(s!=null)s.weightNormMisses++;}
    static void linearVector(){Stats s=current();if(s!=null)s.linearVectorCalls++;}
    static void linearScalar(){Stats s=current();if(s!=null)s.linearScalarCalls++;}
    static void convVector(){Stats s=current();if(s!=null)s.convVectorCalls++;}
    static void convScalar(){Stats s=current();if(s!=null)s.convScalarCalls++;}
    static void convTransposeParallel(){Stats s=current();if(s!=null)s.convTransposeParallelCalls++;}
    static void convTransposeScalar(){Stats s=current();if(s!=null)s.convTransposeScalarCalls++;}
    static void lstmVector(){Stats s=current();if(s!=null)s.lstmVectorCalls++;}
    static void lstmScalar(){Stats s=current();if(s!=null)s.lstmScalarCalls++;}
    static void convThreads(int n){Stats s=current();if(s==null)return;if(n==4)s.convThreads4Calls++;else if(n==8)s.convThreads8Calls++;else if(n==12)s.convThreads12Calls++;else s.convThreadsOtherCalls++;}
    static void convGpu(long h2d,long kernel,long d2h){Stats s=current();if(s==null)return;s.convGpuCalls++;s.cudaH2dNs+=h2d;s.cudaKernelNs+=kernel;s.cudaD2hNs+=d2h;}
    static void convTransposeGpu(long h2d,long kernel,long d2h){Stats s=current();if(s==null)return;s.convTransposeGpuCalls++;s.cudaH2dNs+=h2d;s.cudaKernelNs+=kernel;s.cudaD2hNs+=d2h;}
    static void cudaGate(boolean gpu){Stats s=current();if(s==null)return;if(gpu)s.cudaGateGpu++;else s.cudaGateCpu++;}
    static void convGeometry(String key,long ns,boolean vector){
        Stats s=current();if(s==null)return;
        s.convGeometryNs.merge(key,ns,Long::sum);
        s.convGeometryCalls.merge(key,1L,Long::sum);
        (vector?s.convGeometryVector:s.convGeometryScalar).merge(key,1L,Long::sum);
    }
    static void convGeometryGpu(String key,long ns){
        Stats s=current();if(s==null)return;s.convGeometryNs.merge(key,ns,Long::sum);s.convGeometryCalls.merge(key,1L,Long::sum);s.convGeometryGpu.merge(key,1L,Long::sum);
    }
    static void convTransposeGeometry(String key,long ns,boolean parallel){
        Stats s=current();if(s==null)return;
        s.convTransposeGeometryNs.merge(key,ns,Long::sum);
        s.convTransposeGeometryCalls.merge(key,1L,Long::sum);
        (parallel?s.convTransposeGeometryParallel:s.convTransposeGeometryScalar).merge(key,1L,Long::sum);
    }
    static void convTransposeGeometryGpu(String key,long ns){
        Stats s=current();if(s==null)return;s.convTransposeGeometryNs.merge(key,ns,Long::sum);s.convTransposeGeometryCalls.merge(key,1L,Long::sum);s.convTransposeGeometryGpu.merge(key,1L,Long::sum);
    }

    static void signal(String stage,float[][] x){
        if(!ENABLED||x==null||x.length==0)return;
        long n=0;double ss=0;float min=Float.POSITIVE_INFINITY,max=Float.NEGATIVE_INFINITY,peak=0;
        for(float[] row:x){if(row==null)continue;for(float v:row){if(!Float.isFinite(v))continue;n++;if(v<min)min=v;if(v>max)max=v;float a=Math.abs(v);if(a>peak)peak=a;ss+=(double)v*v;}}
        if(n==0){min=max=peak=0;}
        KAIKokoroLog.out("[KAI-KOKORO-AMP]","stage="+stage+" channels="+x.length+" values="+n+
                " min="+fmt(min)+" max="+fmt(max)+" peak="+fmt(peak)+" rms="+fmt(n==0?0:Math.sqrt(ss/n)));
    }

    static void signal(String stage,float[] x){
        if(!ENABLED||x==null)return;
        long n=0;double ss=0;float min=Float.POSITIVE_INFINITY,max=Float.NEGATIVE_INFINITY,peak=0;
        for(float v:x){if(!Float.isFinite(v))continue;n++;if(v<min)min=v;if(v>max)max=v;float a=Math.abs(v);if(a>peak)peak=a;ss+=(double)v*v;}
        if(n==0){min=max=peak=0;}
        KAIKokoroLog.out("[KAI-KOKORO-AMP]","stage="+stage+" values="+n+
                " min="+fmt(min)+" max="+fmt(max)+" peak="+fmt(peak)+" rms="+fmt(n==0?0:Math.sqrt(ss/n)));
    }

    static void print(Stats s,long totalNs,double audioSeconds){
        if(s==null)return;
        KAIKokoroLog.out("[KAI-KOKORO-PROFILE]","BEGIN version=V6.37.0 audioSeconds="+fmt(audioSeconds)+
                " total.ms="+ms(totalNs)+" rtf="+fmt(audioSeconds>0?(totalNs/1e9)/audioSeconds:0));
        for(Map.Entry<String,Long> e:s.stageNs.entrySet())
            KAIKokoroLog.out("[KAI-KOKORO-PROFILE]","stage."+e.getKey()+".ms="+ms(e.getValue()));
        for(Map.Entry<String,Long> e:s.opNs.entrySet()){
            long calls=s.opCalls.getOrDefault(e.getKey(),0L);
            KAIKokoroLog.out("[KAI-KOKORO-PROFILE]","op."+e.getKey()+".calls="+calls+" ms="+ms(e.getValue()));
        }
        KAIKokoroLog.out("[KAI-KOKORO-PROFILE]","weightNorm.cacheHits="+s.weightNormHits+" cacheMisses="+s.weightNormMisses);
        KAIKokoroLog.out("[KAI-KOKORO-PROFILE]","fastpath.linear.vector="+s.linearVectorCalls+" scalar="+s.linearScalarCalls+
                " conv1d.vector="+s.convVectorCalls+" scalar="+s.convScalarCalls+
                " convTranspose.parallel="+s.convTransposeParallelCalls+" scalar="+s.convTransposeScalarCalls+
                " lstm.vector="+s.lstmVectorCalls+" scalar="+s.lstmScalarCalls+
                " conv1d.gpu="+s.convGpuCalls+" convTranspose.gpu="+s.convTransposeGpuCalls+
                " convThreads.4="+s.convThreads4Calls+" convThreads.8="+s.convThreads8Calls+" convThreads.12="+s.convThreads12Calls+" convThreads.other="+s.convThreadsOtherCalls);
        KAIKokoroLog.out("[KAI-KOKORO-PROFILE]","cuda.status="+KAIKokoroMath.cudaStatus()+" gates.gpu="+s.cudaGateGpu+" gates.cpu="+s.cudaGateCpu+
                " h2d.ms="+ms(s.cudaH2dNs)+" kernel.ms="+ms(s.cudaKernelNs)+" d2h.ms="+ms(s.cudaD2hNs));
        List<Map.Entry<String,Long>> geoms=new ArrayList<>(s.convGeometryNs.entrySet());
        geoms.sort(Map.Entry.<String,Long>comparingByValue(Comparator.reverseOrder()));
        int rank=0;for(Map.Entry<String,Long> e:geoms){if(rank>=16)break;String k=e.getKey();
            KAIKokoroLog.out("[KAI-KOKORO-PROFILE]","conv1d.geometry.rank="+(++rank)+" key="+k+
                    " calls="+s.convGeometryCalls.getOrDefault(k,0L)+" vector="+s.convGeometryVector.getOrDefault(k,0L)+
                    " scalar="+s.convGeometryScalar.getOrDefault(k,0L)+" gpu="+s.convGeometryGpu.getOrDefault(k,0L)+" ms="+ms(e.getValue()));
        }
        List<Map.Entry<String,Long>> tgeoms=new ArrayList<>(s.convTransposeGeometryNs.entrySet());
        tgeoms.sort(Map.Entry.<String,Long>comparingByValue(Comparator.reverseOrder()));
        rank=0;for(Map.Entry<String,Long> e:tgeoms){if(rank>=8)break;String k=e.getKey();
            KAIKokoroLog.out("[KAI-KOKORO-PROFILE]","convTranspose.geometry.rank="+(++rank)+" key="+k+
                    " calls="+s.convTransposeGeometryCalls.getOrDefault(k,0L)+" parallel="+s.convTransposeGeometryParallel.getOrDefault(k,0L)+
                    " scalar="+s.convTransposeGeometryScalar.getOrDefault(k,0L)+" gpu="+s.convTransposeGeometryGpu.getOrDefault(k,0L)+" ms="+ms(e.getValue()));
        }
        KAIKokoroLog.out("[KAI-KOKORO-PROFILE]","END");
    }

    private static String ms(long ns){return String.format(Locale.ROOT,"%.3f",ns/1_000_000.0);}
    private static String fmt(double v){return String.format(Locale.ROOT,"%.6f",v);}
}
