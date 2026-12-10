package cl.mc3d.kai.kokoro;

import java.util.LinkedHashMap;
import java.util.Map;

/** Regression test for legacy weight_g/weight_v topology discovery. */
public final class KAIKokoroLegacyWeightNormSelfTest {
    private KAIKokoroLegacyWeightNormSelfTest() {}
    public static void main(String[] args) {
        Map<String,KAIKokoroTensor> m=new LinkedHashMap<>();
        KAIKokoroTensor legacy=new KAIKokoroTensor("legacy", new int[]{1,1,1}, new float[]{3f});
        m.put("decoder.encode.conv1x1.weight_v", legacy);
        m.put("decoder.encode.conv1x1.weight_g", new KAIKokoroTensor("legacy_g", new int[]{1,1,1}, new float[]{2f}));
        if(!KAIKokoroMath.hasWeight(m,"decoder.encode.conv1x1")) throw new AssertionError("legacy weight_v not detected");
        if(KAIKokoroMath.weightTensor(m,"decoder.encode.conv1x1")!=legacy) throw new AssertionError("legacy alias did not resolve to weight_v");
        float ew=KAIKokoroMath.effectiveWeight(m,"decoder.encode.conv1x1")[0];
        if(Math.abs(ew-2f)>1e-5f) throw new AssertionError("legacy effective WeightNorm mismatch: "+ew);
        m.clear();
        KAIKokoroTensor modern=new KAIKokoroTensor("modern", new int[]{1,1,1}, new float[]{1f});
        m.put("decoder.decode.3.pool.parametrizations.weight.original1", modern);
        if(!KAIKokoroMath.hasWeight(m,"decoder.decode.3.pool")) throw new AssertionError("modern parametrized weight not detected");
        if(KAIKokoroMath.weightTensor(m,"decoder.decode.3.pool")!=modern) throw new AssertionError("modern alias did not resolve to original1");
        m.clear();
        KAIKokoroTensor direct=new KAIKokoroTensor("direct", new int[]{1,1,1}, new float[]{1f});
        m.put("x.weight", direct);
        if(!KAIKokoroMath.hasWeight(m,"x")) throw new AssertionError("direct weight not detected");
        if(KAIKokoroMath.weightTensor(m,"x")!=direct) throw new AssertionError("direct alias did not resolve to weight");
        if(KAIKokoroMath.hasWeight(m,"missing")) throw new AssertionError("false positive");
        System.out.println("KAIKokoroLegacyWeightNormSelfTest PASS aliasResolver=UNIFIED legacy=weight_v modern=original1 direct=weight effectiveWeight=PASS");
    }
}
