package cl.mc3d.kai.whisper;

import java.util.List;

/** V6.32.0 OpenAI-Whisper compatible timestamp token masking/greedy selection for KAI. */
public final class KAIWhisperTimestampRules {
    private KAIWhisperTimestampRules() {}

    public static int select(float[] source,KAIWhisperTokenizer tok,List<Integer> generated,boolean firstSample) {
        return select(source,tok,generated,firstSample,Integer.MAX_VALUE);
    }

    /** Same timestamp rules, additionally suppressing timestamp tokens beyond the physical audio window. */
    public static int select(float[] source,KAIWhisperTokenizer tok,List<Integer> generated,boolean firstSample,int maxTimestampToken) {
        float[] logits=source.clone();
        int eot=tok.eot(), ts=tok.timestampBegin();
        int maxTs=Math.min(logits.length-1,Math.max(ts,maxTimestampToken));
        if(tok.noTimestamps()>=0 && tok.noTimestamps()<logits.length) logits[tok.noTimestamps()]=Float.NEGATIVE_INFINITY;
        for(int i=eot+1;i<Math.min(ts,logits.length);i++) logits[i]=Float.NEGATIVE_INFINITY;
        for(int i=Math.max(ts,maxTs+1);i<logits.length;i++) logits[i]=Float.NEGATIVE_INFINITY;

        boolean lastTs=!generated.isEmpty() && tok.isTimestamp(generated.get(generated.size()-1));
        boolean penultimateTs=generated.size()<2 || tok.isTimestamp(generated.get(generated.size()-2));
        if(lastTs) {
            if(penultimateTs) {
                for(int i=ts;i<logits.length;i++) logits[i]=Float.NEGATIVE_INFINITY;
            } else {
                for(int i=0;i<Math.min(eot,logits.length);i++) logits[i]=Float.NEGATIVE_INFINITY;
            }
        }

        int lastTimestamp=-1;
        for(int id:generated) if(tok.isTimestamp(id)) lastTimestamp=id;
        if(lastTimestamp>=ts) {
            int minimum=(lastTs && !penultimateTs)?lastTimestamp:lastTimestamp+1;
            for(int i=ts;i<Math.min(minimum,logits.length);i++) logits[i]=Float.NEGATIVE_INFINITY;
        }

        if(firstSample) {
            for(int i=0;i<Math.min(ts,logits.length);i++) logits[i]=Float.NEGATIVE_INFINITY;
            int maxInitial=ts+50; // 1.00 s / 0.02 s
            for(int i=Math.min(logits.length,maxInitial+1);i<logits.length;i++) logits[i]=Float.NEGATIVE_INFINITY;
        }

        double timestampLse=logSumExp(logits,ts,Math.min(logits.length,maxTs+1));
        float maxText=-Float.MAX_VALUE;
        for(int i=0;i<Math.min(ts,logits.length);i++) if(logits[i]>maxText) maxText=logits[i];
        if(timestampLse>maxText) for(int i=0;i<Math.min(ts,logits.length);i++) logits[i]=Float.NEGATIVE_INFINITY;
        return KAIWhisperDecodingMath.argmax(logits);
    }

    private static double logSumExp(float[] values,int from,int to) {
        if(from>=to) return Double.NEGATIVE_INFINITY;
        float max=-Float.MAX_VALUE;
        for(int i=from;i<to;i++) if(values[i]>max) max=values[i];
        if(!Float.isFinite(max)) return Double.NEGATIVE_INFINITY;
        double sum=0.0;
        for(int i=from;i<to;i++) if(Float.isFinite(values[i])) sum+=Math.exp(values[i]-max);
        return max+Math.log(Math.max(Double.MIN_VALUE,sum));
    }
}
