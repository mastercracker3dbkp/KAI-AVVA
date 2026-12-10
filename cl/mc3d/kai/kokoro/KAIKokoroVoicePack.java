package cl.mc3d.kai.kokoro;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

/** Kokoro style/voice pack. Supports official PyTorch .pt and raw float32 .bin packs. */
public final class KAIKokoroVoicePack {
    private final Path path;
    private final float[] rows;
    private final int rowCount;

    private KAIKokoroVoicePack(Path path,float[] rows,int rowCount){this.path=path;this.rows=rows;this.rowCount=rowCount;}

    public static KAIKokoroVoicePack load(Path path) throws IOException {
        if(path==null||!Files.isRegularFile(path))throw new IOException("Kokoro voice file not found: "+path);
        String n=path.getFileName().toString().toLowerCase();
        if(n.endsWith(".bin")){
            byte[] raw=Files.readAllBytes(path);
            if(raw.length% (256*4)!=0)throw new IOException("Raw Kokoro voice pack is not float32 x 256: "+path);
            float[] f=new float[raw.length/4];ByteBuffer b=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);for(int i=0;i<f.length;i++)f[i]=b.getFloat();
            return new KAIKokoroVoicePack(path,f,f.length/256);
        }
        KAIKokoroTorchCheckpoint.Loaded l=KAIKokoroTorchCheckpoint.load(path);
        KAIKokoroTensor candidate=null;
        for(Map.Entry<String,KAIKokoroTensor> e:l.tensors().entrySet()){
            KAIKokoroTensor t=e.getValue();
            if(t.rank()>=1&&t.dim(t.rank()-1)==256){candidate=t;break;}
        }
        if(candidate==null)throw new IOException("Kokoro voice checkpoint has no tensor ending in 256 features: "+path);
        int rows=candidate.size()/256;
        return new KAIKokoroVoicePack(path,candidate.data().clone(),rows);
    }

    /** Official demo uses pack[len(phonemes)-1]. */
    public float[] styleForPhonemes(String phonemes){
        int len=phonemes==null?0:phonemes.codePointCount(0,phonemes.length());
        int row=Math.max(0,Math.min(rowCount-1,len-1));
        float[] s=new float[256];System.arraycopy(rows,row*256,s,0,256);return s;
    }
    public int rows(){return rowCount;}
    public Path path(){return path;}
}
