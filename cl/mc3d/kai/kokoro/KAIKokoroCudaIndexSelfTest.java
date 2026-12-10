package cl.mc3d.kai.kokoro;

import java.util.Random;

/** CPU emulation of the V6.32.0 CUDA indexing equations. No GPU required. */
public final class KAIKokoroCudaIndexSelfTest {
    private KAIKokoroCudaIndexSelfTest(){}
    public static void main(String[] args){
        Random r=new Random(0x63120L);
        checkConv(r,22,32,22,12,601,6,3,1,1);
        checkConv(r,8,8,4,5,97,1,4,2,2);
        checkConvT(r,32,24,12,129,6,3,0,1,1);
        checkConvT(r,8,2,3,17,2,1,1,1,4);
        System.out.println("KAIKokoroCudaIndexSelfTest PASS V6.32.0");
    }
    private static void checkConv(Random r,int in,int out,int inpg,int k,int T,int stride,int pad,int dil,int groups){
        float[][]x=random2(r,in,T);float[]w=random1(r,out*inpg*k),b=random1(r,out);
        float[][]ref=KAIKokoroMath.conv1dScalar(x,w,out,inpg,k,b,stride,pad,dil,groups);
        float[][]got=emulateConv(x,w,out,inpg,k,b,stride,pad,dil,groups);
        check("conv1d",ref,got,5e-4f);
    }
    private static float[][] emulateConv(float[][]x,float[]w,int out,int inpg,int k,float[]b,int stride,int pad,int dil,int groups){
        int T=x[0].length,outT=(T+2*pad-dil*(k-1)-1)/stride+1,opg=out/groups;float[][]y=new float[out][outT];
        for(int idx=0;idx<out*outT;idx++){int oc=idx/outT,ot=idx%outT,g=oc/opg,in0=g*inpg;float sum=b==null?0:b[oc];
            for(int lic=0;lic<inpg;lic++){int ic=in0+lic,wb=(oc*inpg+lic)*k;for(int q=0;q<k;q++){int ix=ot*stride-pad+q*dil;if(ix>=0&&ix<T)sum+=x[ic][ix]*w[wb+q];}}y[oc][ot]=sum;}
        return y;
    }
    private static void checkConvT(Random r,int in,int outpg,int k,int T,int stride,int pad,int outPad,int dil,int groups){
        float[][]x=random2(r,in,T);float[]w=random1(r,in*outpg*k),b=random1(r,outpg*groups);
        float[][]ref=KAIKokoroMath.convTranspose1dScalar(x,w,in,outpg,k,b,stride,pad,outPad,dil,groups);
        float[][]got=emulateConvT(x,w,in,outpg,k,b,stride,pad,outPad,dil,groups);
        check("convTranspose1d",ref,got,5e-4f);
    }
    private static float[][] emulateConvT(float[][]x,float[]w,int in,int outpg,int k,float[]b,int stride,int pad,int outPad,int dil,int groups){
        int T=x[0].length,out=outpg*groups,outT=(T-1)*stride-2*pad+dil*(k-1)+outPad+1,inpg=in/groups;float[][]y=new float[out][outT];
        for(int idx=0;idx<out*outT;idx++){int oc=idx/outT,ot=idx%outT,g=oc/outpg,loc=oc%outpg,ic0=g*inpg;float sum=b==null?0:b[oc];
            for(int lic=0;lic<inpg;lic++){int ic=ic0+lic,wb=(ic*outpg+loc)*k;for(int q=0;q<k;q++){int n=ot+pad-q*dil;if(n<0||n%stride!=0)continue;int tt=n/stride;if(tt<T)sum+=x[ic][tt]*w[wb+q];}}y[oc][ot]=sum;}
        return y;
    }
    private static float[][] random2(Random r,int a,int b){float[][]x=new float[a][b];for(int i=0;i<a;i++)for(int j=0;j<b;j++)x[i][j]=(r.nextFloat()-.5f)*.2f;return x;}
    private static float[] random1(Random r,int n){float[]x=new float[n];for(int i=0;i<n;i++)x[i]=(r.nextFloat()-.5f)*.2f;return x;}
    private static void check(String name,float[][]a,float[][]b,float tol){float m=0;for(int i=0;i<a.length;i++)for(int j=0;j<a[i].length;j++)m=Math.max(m,Math.abs(a[i][j]-b[i][j]));if(m>tol)throw new AssertionError(name+" maxAbs="+m+" tol="+tol);System.out.println("[KAI-KOKORO-CUDA-INDEX-TEST] "+name+" maxAbs="+m+" tol="+tol);}
}
