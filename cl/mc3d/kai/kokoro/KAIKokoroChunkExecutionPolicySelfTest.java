package cl.mc3d.kai.kokoro;

/** Dependency-free policy test for adaptive chunk/CPU budgeting. */
public final class KAIKokoroChunkExecutionPolicySelfTest {
    private KAIKokoroChunkExecutionPolicySelfTest() {}

    public static void main(String[] args){
        String[] keys={
            "kai.kokoro.chunk.adaptive",
            "kai.kokoro.chunk.parallelism",
            "kai.kokoro.chunk.parallel.max",
            "kai.kokoro.chunk.min.cpus.per.worker",
            "kai.kokoro.chunk.cuda.parallel.max",
            "kai.kokoro.chunk.adaptive.minOverlapFactor",
            "kai.kokoro.chunk.adaptive.poor.limit",
            "kai.kokoro.chunk.adaptive.cooldown.requests"
        };
        String[] old=new String[keys.length];
        for(int i=0;i<keys.length;i++)old[i]=System.getProperty(keys[i]);
        try{
            System.setProperty("kai.kokoro.chunk.adaptive","true");
            System.setProperty("kai.kokoro.chunk.parallelism","0");
            System.setProperty("kai.kokoro.chunk.parallel.max","4");
            System.setProperty("kai.kokoro.chunk.min.cpus.per.worker","4");
            System.setProperty("kai.kokoro.chunk.cuda.parallel.max","2");
            System.setProperty("kai.kokoro.chunk.adaptive.minOverlapFactor","1.10");
            System.setProperty("kai.kokoro.chunk.adaptive.poor.limit","2");
            System.setProperty("kai.kokoro.chunk.adaptive.cooldown.requests","2");

            KAIKokoroChunkExecutionPolicy cpu=new KAIKokoroChunkExecutionPolicy();
            var cpuDecision=cpu.decide(8,true,16,12,false);
            require(cpuDecision.parallelism()==4,"CPU auto parallelism expected 4: "+cpuDecision);
            require(cpuDecision.convThreadsPerChunk()==4,"CPU per-chunk budget expected 4: "+cpuDecision);

            KAIKokoroChunkExecutionPolicy cuda=new KAIKokoroChunkExecutionPolicy();
            var cudaDecision=cuda.decide(8,true,16,12,true);
            require(cudaDecision.parallelism()==2,"CUDA serialized-lane cap expected 2: "+cudaDecision);
            require(cudaDecision.convThreadsPerChunk()==8,"CUDA per-chunk budget expected 8: "+cudaDecision);

            KAIKokoroChunkExecutionPolicy small=new KAIKokoroChunkExecutionPolicy();
            var smallDecision=small.decide(4,true,4,12,false);
            require(smallDecision.parallelism()==1,"Small CPU host must stay sequential: "+smallDecision);

            KAIKokoroChunkExecutionPolicy fallback=new KAIKokoroChunkExecutionPolicy();
            var d1=fallback.decide(4,true,16,12,false);
            fallback.observe(d1,100,105); // 1.05 < 1.10
            var d2=fallback.decide(4,true,16,12,false);
            fallback.observe(d2,100,104); // second poor request -> cooldown
            var d3=fallback.decide(4,true,16,12,false);
            require(d3.parallelism()==1&&"ADAPTIVE_COOLDOWN".equals(d3.reason()),"Expected conservative cooldown: "+d3);

            System.out.println("KAIKokoroChunkExecutionPolicySelfTest PASS cpuParallelism=4 cpuBudget=4 cudaParallelism=2 cudaBudget=8 cooldown=true");
        }finally{
            for(int i=0;i<keys.length;i++){
                if(old[i]==null)System.clearProperty(keys[i]); else System.setProperty(keys[i],old[i]);
            }
        }
    }

    private static void require(boolean condition,String message){if(!condition)throw new AssertionError(message);}
}
