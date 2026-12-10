package cl.mc3d.kai.kokoro;

import cl.mc3d.kai.audio.KAIWavStreamWriter;
import javax.sound.sampled.AudioFormat;
import java.io.File;
import java.io.IOException;
import java.util.Locale;

/** JavaSound/Phoenix-compatible 24 kHz Kokoro WAV output. */
public final class KAIKokoroAudio {
    private KAIKokoroAudio() {}

    /** Raw float-domain quality diagnostics measured before PCM16 clamping. */
    public record Stats(int samples,float min,float max,float peak,double rms,long overOne,long nearClip,long nonFinite) {
        public double overOnePct(){return samples==0?0.0:100.0*overOne/samples;}
        public double nearClipPct(){return samples==0?0.0:100.0*nearClip/samples;}
        public String describe(){
            return "samples="+samples+
                    " min="+String.format(Locale.ROOT,"%.6f",min)+
                    " max="+String.format(Locale.ROOT,"%.6f",max)+
                    " peak="+String.format(Locale.ROOT,"%.6f",peak)+
                    " rms="+String.format(Locale.ROOT,"%.6f",rms)+
                    " over1="+overOne+
                    " over1Pct="+String.format(Locale.ROOT,"%.4f",overOnePct())+
                    " nearClip="+nearClip+
                    " nearClipPct="+String.format(Locale.ROOT,"%.4f",nearClipPct())+
                    " nonFinite="+nonFinite;
        }
    }

    public static Stats analyze(float[] audio){
        if(audio==null||audio.length==0)return new Stats(0,0,0,0,0,0,0,0);
        float min=Float.POSITIVE_INFINITY,max=Float.NEGATIVE_INFINITY,peak=0;double sq=0;long over=0,near=0,nf=0;
        for(float f:audio){
            if(!Float.isFinite(f)){nf++;continue;}
            if(f<min)min=f;if(f>max)max=f;float a=Math.abs(f);if(a>peak)peak=a;sq+=(double)f*f;
            if(a>1.0f)over++;if(a>=0.999f)near++;
        }
        int finite=audio.length-(int)Math.min(Integer.MAX_VALUE,nf);
        if(finite<=0){min=max=peak=0;}
        return new Stats(audio.length,min,max,peak,finite<=0?0:Math.sqrt(sq/finite),over,near,nf);
    }

    public static Stats writeWav(File file,float[] audio) throws IOException {
        Stats stats=analyze(audio);
        KAIKokoroLog.out("[KAI-KOKORO-AUDIO]","preWav "+stats.describe()+" policy=REFERENCE_RAW_FLOAT_DIAGNOSTICS_THEN_PCM16_RANGE_GUARD_V6.32.0");
        if(stats.overOne()>0)KAIKokoroLog.out("[KAI-KOKORO-AUDIO]","WARNING raw samples exceed PCM range; clipping will occur over1Pct="+
                String.format(Locale.ROOT,"%.4f",stats.overOnePct()));
        AudioFormat format=new AudioFormat(AudioFormat.Encoding.PCM_SIGNED,KAIKokoroModel.SAMPLE_RATE,16,1,2,KAIKokoroModel.SAMPLE_RATE,false);
        byte[] buf=new byte[Math.max(2,Math.min(16384,audio.length*2))];
        try(KAIWavStreamWriter out=new KAIWavStreamWriter(file,format)){
            int i=0;while(i<audio.length){int samples=Math.min(buf.length/2,audio.length-i);for(int j=0;j<samples;j++){float f=audio[i+j];if(!Float.isFinite(f))f=0;f=Math.max(-1f,Math.min(1f,f));int sv=Math.round(f*32767f);buf[2*j]=(byte)(sv&255);buf[2*j+1]=(byte)((sv>>>8)&255);}out.write(buf,0,samples*2);i+=samples;}
        }
        return stats;
    }
}
