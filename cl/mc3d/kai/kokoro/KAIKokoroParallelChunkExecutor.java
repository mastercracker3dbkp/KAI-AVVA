package cl.mc3d.kai.kokoro;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Executes independent Kokoro text chunks concurrently while returning results
 * in the original semantic order. CUDA safety is enforced by the Kokoro CUDA
 * engine itself; this executor only coordinates chunk-level work.
 */
final class KAIKokoroParallelChunkExecutor {
    private KAIKokoroParallelChunkExecutor() {}

    @FunctionalInterface
    interface ChunkWork<T> {
        T run(String chunk,int index,int count) throws Exception;
    }

    static <T> List<T> execute(List<String> chunks,int requestedParallelism,ChunkWork<T> work) throws Exception {
        if(chunks==null||chunks.isEmpty())return List.of();
        int count=chunks.size();
        int parallelism=Math.max(1,Math.min(count,requestedParallelism));
        if(parallelism==1){
            ArrayList<T> out=new ArrayList<>(count);
            for(int i=0;i<count;i++)out.add(work.run(chunks.get(i),i+1,count));
            return out;
        }

        AtomicInteger threadSeq=new AtomicInteger();
        ThreadFactory factory=r->{
            Thread t=new Thread(r,"kai-kokoro-chunk-"+threadSeq.incrementAndGet());
            t.setDaemon(true);
            return t;
        };
        ExecutorService pool=Executors.newFixedThreadPool(parallelism,factory);
        ArrayList<Future<T>> futures=new ArrayList<>(count);
        try{
            for(int i=0;i<count;i++){
                final int index=i;
                futures.add(pool.submit(()->work.run(chunks.get(index),index+1,count)));
            }
            ArrayList<T> ordered=new ArrayList<>(count);
            for(Future<T> future:futures)ordered.add(await(future));
            return ordered;
        }catch(Exception|Error failure){
            for(Future<T> future:futures)future.cancel(true);
            throw failure;
        }finally{
            pool.shutdownNow();
        }
    }

    private static <T> T await(Future<T> future) throws Exception {
        try{return future.get();}
        catch(InterruptedException ex){Thread.currentThread().interrupt();throw ex;}
        catch(ExecutionException ex){
            Throwable cause=ex.getCause();
            if(cause instanceof Exception e)throw e;
            if(cause instanceof Error e)throw e;
            throw new IllegalStateException(cause);
        }
    }
}
