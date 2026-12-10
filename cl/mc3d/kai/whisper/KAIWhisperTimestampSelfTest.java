package cl.mc3d.kai.whisper;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** V6.32.0 synthetic timestamp-rule certification independent of a physical Whisper model. */
public final class KAIWhisperTimestampSelfTest {
    public static void main(String[] args) {
        KAIWhisperTokenizer tok=KAIWhisperTokenizer.fromEmbeddedVocabulary(List.of(new byte[]{32}),51865);
        int ts=tok.timestampBegin();
        float[] logits=new float[51865];

        Arrays.fill(logits,-100f);
        logits[0]=100f; logits[ts+10]=10f; logits[ts+100]=20f;
        int a=KAIWhisperTimestampRules.select(logits,tok,new ArrayList<>(),true);
        boolean initial=a==ts+10;

        Arrays.fill(logits,-100f);
        logits[0]=5f; logits[ts+20]=100f;
        int b=KAIWhisperTimestampRules.select(logits,tok,new ArrayList<>(List.of(ts+10)),false);
        boolean pairRule=b==0;

        Arrays.fill(logits,-100f);
        logits[0]=10f; logits[ts+5]=100f; logits[ts+20]=30f;
        int c=KAIWhisperTimestampRules.select(logits,tok,new ArrayList<>(List.of(ts+10,0)),false);
        boolean monotonic=c==ts+20;

        Arrays.fill(logits,-100f);
        logits[tok.eot()]=20f; logits[ts+21]=10f; logits[0]=100f;
        int d=KAIWhisperTimestampRules.select(logits,tok,new ArrayList<>(List.of(ts+10,0,ts+20)),false);
        boolean closeOrEot=d==tok.eot();

        Arrays.fill(logits,-100f);
        logits[ts+20]=20f; logits[ts+100]=100f;
        int e=KAIWhisperTimestampRules.select(logits,tok,new ArrayList<>(),false,ts+50);
        boolean physicalRange=e==ts+20;

        boolean pass=initial&&pairRule&&monotonic&&closeOrEot&&physicalRange;
        System.out.println("[KAI-WHISPER-TIMESTAMP-SELFTEST] initialMax1s="+(initial?"PASS":"FAIL")
                +" pairRule="+(pairRule?"PASS":"FAIL")+" monotonic="+(monotonic?"PASS":"FAIL")
                +" eotAfterClosedCue="+(closeOrEot?"PASS":"FAIL")+" physicalRange="+(physicalRange?"PASS":"FAIL")
                +" RESULT="+(pass?"PASS":"FAIL"));
        if(!pass) throw new AssertionError("timestamp rules failed: "+a+","+b+","+c+","+d+","+e);
    }
}
