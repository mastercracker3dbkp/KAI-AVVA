package cl.mc3d.kai.kokoro;

import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/** Dependency-free concurrency/order test for chunk execution. */
public final class KAIKokoroParallelChunkSelfTest {
    private KAIKokoroParallelChunkSelfTest() {}
    public static void main(String[] args) throws Exception {
        List<String> chunks=List.of("A","B","C","D");
        CountDownLatch started=new CountDownLatch(2);
        CountDownLatch release=new CountDownLatch(1);
        AtomicInteger active=new AtomicInteger();
        AtomicInteger maxActive=new AtomicInteger();
        List<String> out=KAIKokoroParallelChunkExecutor.execute(chunks,2,(chunk,index,count)->{
            int now=active.incrementAndGet();
            maxActive.accumulateAndGet(now,Math::max);
            try{
                if(index<=2){
                    started.countDown();
                    if(!started.await(2,TimeUnit.SECONDS))throw new AssertionError("Parallel workers did not overlap");
                    if(index==2)release.countDown();
                    if(!release.await(2,TimeUnit.SECONDS))throw new AssertionError("Parallel release timed out");
                }
                if(index==1)Thread.sleep(40); // force completion order != semantic order
                return index+":"+chunk;
            }finally{active.decrementAndGet();}
        });
        if(maxActive.get()<2)throw new AssertionError("Expected chunk concurrency >=2, got "+maxActive.get());
        if(!out.equals(List.of("1:A","2:B","3:C","4:D")))throw new AssertionError("Join order changed: "+out);

        List<String> sequential=KAIKokoroParallelChunkExecutor.execute(chunks,1,(chunk,index,count)->index+":"+chunk);
        if(!sequential.equals(out))throw new AssertionError("Parallel/sequential ordering differs");
        System.out.println("KAIKokoroParallelChunkSelfTest PASS parallelism=2 maxActive="+maxActive.get()+" ordered=true");
    }
}
