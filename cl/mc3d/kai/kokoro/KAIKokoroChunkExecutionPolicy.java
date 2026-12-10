package cl.mc3d.kai.kokoro;

import java.util.Locale;

/**
 * Chooses chunk-level parallelism and the per-chunk CPU convolution budget.
 *
 * The policy treats user properties as upper bounds, not as permission to
 * oversubscribe the host.  When the serialized CUDA lane is enabled, AUTO is
 * deliberately capped lower because only CPU stages can overlap freely.
 */
final class KAIKokoroChunkExecutionPolicy {
    record Decision(
            boolean adaptive,
            boolean parallel,
            int parallelism,
            int convThreadsPerChunk,
            int availableProcessors,
            int convThreadsMax,
            boolean cudaRequested,
            String reason) {}

    private int poorOverlapStreak;
    private int cooldownRemaining;

    synchronized Decision decide(int chunkCount,boolean parallelEnabled,int availableProcessors,int convThreadsMax,boolean cudaRequested){
        int chunks=Math.max(1,chunkCount);
        int cpus=Math.max(1,availableProcessors);
        int convMax=Math.max(1,convThreadsMax);
        boolean adaptive=Boolean.parseBoolean(System.getProperty("kai.kokoro.chunk.adaptive","true"));

        if(!parallelEnabled||chunks<2){
            return decision(adaptive,1,cpus,convMax,cudaRequested,parallelEnabled?"SINGLE_CHUNK":"PARALLEL_DISABLED");
        }

        if(adaptive && cooldownRemaining>0){
            cooldownRemaining--;
            return decision(true,1,cpus,convMax,cudaRequested,"ADAPTIVE_COOLDOWN");
        }

        int requested=parseInt("kai.kokoro.chunk.parallelism",adaptive?0:2,0,256);
        int parallelism;
        String reason;
        if(adaptive){
            int maxParallel=parseInt("kai.kokoro.chunk.parallel.max",4,1,256);
            int minCpuPerChunk=parseInt("kai.kokoro.chunk.min.cpus.per.worker",4,1,256);
            int byCpu=Math.max(1,cpus/minCpuPerChunk);
            int cap=requested>0?Math.min(requested,maxParallel):maxParallel;
            if(cudaRequested){
                int cudaCap=parseInt("kai.kokoro.chunk.cuda.parallel.max",2,1,256);
                cap=Math.min(cap,cudaCap);
            }
            parallelism=Math.max(1,Math.min(chunks,Math.min(cap,byCpu)));
            reason=requested>0?"ADAPTIVE_USER_CAP":"ADAPTIVE_AUTO";
        }else{
            int fixed=requested>0?requested:2;
            parallelism=Math.max(1,Math.min(chunks,fixed));
            reason="FIXED_POLICY";
        }

        // Each chunk receives only its fair share of the CPUs.  The global
        // convolution ForkJoinPool remains shared, so total runnable conv work
        // stays bounded by convThreadsMax instead of multiplying by chunks.
        int cpuShare=Math.max(1,cpus/parallelism);
        int convBudget=Math.max(1,Math.min(convMax,cpuShare));
        return new Decision(adaptive,parallelism>1,parallelism,convBudget,cpus,convMax,cudaRequested,reason);
    }

    synchronized Observation observe(Decision decision,long wallMs,long summedChunkMs){
        double overlapFactor=wallMs<=0?1.0:summedChunkMs/(double)wallMs;
        long estimatedOverlapMs=Math.max(0L,summedChunkMs-wallMs);
        double minimum=Double.parseDouble(System.getProperty("kai.kokoro.chunk.adaptive.minOverlapFactor","1.08"));
        int poorLimit=parseInt("kai.kokoro.chunk.adaptive.poor.limit",2,1,32);
        int cooldown=parseInt("kai.kokoro.chunk.adaptive.cooldown.requests",3,1,64);
        boolean poor=decision.adaptive()&&decision.parallelism()>1&&overlapFactor<minimum;
        if(poor){
            poorOverlapStreak++;
            if(poorOverlapStreak>=poorLimit){
                cooldownRemaining=cooldown;
                poorOverlapStreak=0;
            }
        }else if(decision.parallelism()>1){
            poorOverlapStreak=0;
        }
        return new Observation(overlapFactor,estimatedOverlapMs,poor,poorOverlapStreak,cooldownRemaining,minimum);
    }

    record Observation(
            double overlapFactor,
            long estimatedOverlapMs,
            boolean poorOverlap,
            int poorOverlapStreak,
            int cooldownRemaining,
            double minimumOverlapFactor){
        String factor(){return String.format(Locale.ROOT,"%.3f",overlapFactor);}
    }

    private static Decision decision(boolean adaptive,int parallelism,int cpus,int convMax,boolean cudaRequested,String reason){
        int budget=Math.max(1,Math.min(convMax,cpus/Math.max(1,parallelism)));
        return new Decision(adaptive,parallelism>1,parallelism,budget,cpus,convMax,cudaRequested,reason);
    }

    private static int parseInt(String key,int defaultValue,int min,int max){
        int value=Integer.getInteger(key,defaultValue);
        return Math.max(min,Math.min(max,value));
    }
}
