package cl.mc3d.kai.kokoro;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

/** Numerical smoke tests for V6.32.0 CPU fast paths and WeightNorm cache. */
public final class KAIKokoroFastPathSelfTest {
    private KAIKokoroFastPathSelfTest() {}

    public static void main(String[] args) {
        testLinear();
        testConv1d();
        testConv1dDilated();
        testConv1dParallelDilated();
        testConv1dStridedKernelVector();
        testLstmVector();
        testConvTransposeParallel();
        testConvTransposeGrouped();
        testWeightNormCache();
        System.out.println("KAIKokoroFastPathSelfTest PASS");
    }

    private static void testLinear(){
        Random r=new Random(63116);int rows=7,in=37,out=19;
        float[][]x=new float[rows][in];float[]wd=new float[out*in],bd=new float[out];
        fill(r,x);fill(r,wd);fill(r,bd);
        KAIKokoroTensor w=new KAIKokoroTensor("w",new int[]{out,in},wd),b=new KAIKokoroTensor("b",new int[]{out},bd);
        float[][]a=KAIKokoroMath.linearScalar(x,w,b),v=KAIKokoroMath.linearVector(x,w,b);
        assertClose("linear",a,v,3e-5f);
    }

    private static void testConv1d(){
        Random r=new Random(6311601);int in=5,out=7,k=3,T=43,pad=1;
        float[][]x=new float[in][T];float[]w=new float[out*in*k],b=new float[out];fill(r,x);fill(r,w);fill(r,b);
        float[][]ref=KAIKokoroMath.conv1dScalar(x,w,out,in,k,b,1,pad,1,1);
        float[][]fast=KAIKokoroMath.conv1d(x,w,out,in,k,b,1,pad,1,1);
        assertClose("conv1d",ref,fast,5e-5f);
    }

    private static void testConv1dDilated(){
        Random r=new Random(6311602);int in=9,out=13,k=3,T=97,dilation=5,pad=5;
        float[][]x=new float[in][T];float[]w=new float[out*in*k],b=new float[out];fill(r,x);fill(r,w);fill(r,b);
        float[][]ref=KAIKokoroMath.conv1dScalar(x,w,out,in,k,b,1,pad,dilation,1);
        float[][]fast=KAIKokoroMath.conv1d(x,w,out,in,k,b,1,pad,dilation,1);
        assertClose("conv1d-dilation5",ref,fast,5e-4f);
    }

    private static void testConv1dParallelDilated(){
        Random r=new Random(6311603);int in=8,out=16,k=3,T=257,dilation=3,pad=3;
        float[][]x=new float[in][T];float[]w=new float[out*in*k],b=new float[out];fill(r,x);fill(r,w);fill(r,b);
        float[][]ref=KAIKokoroMath.conv1dScalar(x,w,out,in,k,b,1,pad,dilation,1);
        float[][]fast=KAIKokoroMath.conv1d(x,w,out,in,k,b,1,pad,dilation,1);
        assertClose("conv1d-parallel-dilation3",ref,fast,7e-4f);
    }


    private static void testConv1dStridedKernelVector(){
        Random r=new Random(6311901);int in=22,out=32,k=12,T=601,stride=6,pad=3;
        float[][]x=new float[in][T];float[]w=new float[out*in*k],b=new float[out];fill(r,x);fill(r,w);fill(r,b);
        float[][]ref=KAIKokoroMath.conv1dScalar(x,w,out,in,k,b,stride,pad,1,1);
        float[][]fast=KAIKokoroMath.conv1d(x,w,out,in,k,b,stride,pad,1,1);
        assertClose("conv1d-stride6-k12",ref,fast,8e-4f);
    }


    private static void testLstmVector(){
        Random r=new Random(6311802);int T=9,I=24,H=16;String p="lstm.test";Map<String,KAIKokoroTensor>m=new LinkedHashMap<>();
        float[][]x=new float[T][I];fill(r,x);
        float[]wih=new float[4*H*I],whh=new float[4*H*H],bih=new float[4*H],bhh=new float[4*H];fill(r,wih);fill(r,whh);fill(r,bih);fill(r,bhh);
        m.put(p+".weight_ih_l0",new KAIKokoroTensor("wih",new int[]{4*H,I},wih));
        m.put(p+".weight_hh_l0",new KAIKokoroTensor("whh",new int[]{4*H,H},whh));
        m.put(p+".bias_ih_l0",new KAIKokoroTensor("bih",new int[]{4*H},bih));
        m.put(p+".bias_hh_l0",new KAIKokoroTensor("bhh",new int[]{4*H},bhh));
        float[][]ref=KAIKokoroMath.lstmDirectionForTest(x,m,p,false,false);
        float[][]fast=KAIKokoroMath.lstmDirectionForTest(x,m,p,false,true);
        assertClose("lstm-vector",ref,fast,2e-5f);
    }

    private static void testConvTransposeParallel(){
        Random r=new Random(6311701);int in=32,outPerGroup=24,k=12,T=129,stride=6,pad=3,outPad=0,dilation=1,groups=1;
        float[][]x=new float[in][T];float[]w=new float[in*outPerGroup*k],b=new float[outPerGroup*groups];fill(r,x);fill(r,w);fill(r,b);
        float[][]ref=KAIKokoroMath.convTranspose1dScalar(x,w,in,outPerGroup,k,b,stride,pad,outPad,dilation,groups);
        float[][]fast=KAIKokoroMath.convTranspose1d(x,w,in,outPerGroup,k,b,stride,pad,outPad,dilation,groups);
        assertClose("convTranspose-parallel-s6",ref,fast,1e-6f);
    }

    private static void testConvTransposeGrouped(){
        Random r=new Random(6311702);int groups=4,in=16,outPerGroup=5,k=4,T=41,stride=2,pad=1,outPad=1,dilation=1;
        float[][]x=new float[in][T];float[]w=new float[in*outPerGroup*k],b=new float[outPerGroup*groups];fill(r,x);fill(r,w);fill(r,b);
        float[][]ref=KAIKokoroMath.convTranspose1dScalar(x,w,in,outPerGroup,k,b,stride,pad,outPad,dilation,groups);
        float[][]fast=KAIKokoroMath.convTranspose1dParallel(x,w,in,outPerGroup,k,b,stride,pad,outPad,dilation,groups);
        assertClose("convTranspose-grouped",ref,fast,1e-6f);
    }

    private static void testWeightNormCache(){
        Map<String,KAIKokoroTensor>m=new LinkedHashMap<>();String p="decoder.test";
        float[]g={2f,3f},v={1f,2f,2f, 2f,0f,1f};
        m.put(p+".weight_g",new KAIKokoroTensor("g",new int[]{2,1,1},g));
        m.put(p+".weight_v",new KAIKokoroTensor("v",new int[]{2,1,3},v));
        float[]a=KAIKokoroMath.effectiveWeight(m,p),b=KAIKokoroMath.effectiveWeight(m,p);
        if(a!=b)throw new AssertionError("WeightNorm cache did not reuse materialized array");
        KAIKokoroMath.clearEffectiveWeightCache(m);
        int pre=KAIKokoroMath.precomputeEffectiveWeights(m);
        if(pre!=1)throw new AssertionError("WeightNorm precompute expected 1 got "+pre);
        float[]c=KAIKokoroMath.effectiveWeight(m,p);
        if(c==a)throw new AssertionError("WeightNorm cache clear/precompute did not rematerialize");
    }

    private static void fill(Random r,float[]x){for(int i=0;i<x.length;i++)x[i]=(r.nextFloat()-.5f)*.4f;}
    private static void fill(Random r,float[][]x){for(float[]v:x)fill(r,v);}
    private static void assertClose(String name,float[][]a,float[][]b,float tol){
        if(a.length!=b.length)throw new AssertionError(name+" rows");float max=0;
        for(int i=0;i<a.length;i++){if(a[i].length!=b[i].length)throw new AssertionError(name+" cols");for(int j=0;j<a[i].length;j++)max=Math.max(max,Math.abs(a[i][j]-b[i][j]));}
        if(max>tol)throw new AssertionError(name+" maxAbs="+max+" tol="+tol);
        System.out.println("[KAI-KOKORO-FASTPATH-TEST] "+name+" maxAbs="+max+" tol="+tol);
    }
}
