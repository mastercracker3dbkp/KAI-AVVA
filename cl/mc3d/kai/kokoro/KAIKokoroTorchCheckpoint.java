package cl.mc3d.kai.kokoro;

import cl.mc3d.kai.torch.KAITorchCheckpoint;
import cl.mc3d.kai.torch.KAITorchTensor;
import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/** Backward-compatible Kokoro facade over KAI's shared safe PyTorch checkpoint loader. */
public final class KAIKokoroTorchCheckpoint {
    private KAIKokoroTorchCheckpoint() {}
    public static final class Loaded {
        private final Map<String,KAIKokoroTensor> tensors;
        private final Object root;
        Loaded(Map<String,KAIKokoroTensor> tensors,Object root){this.tensors=Map.copyOf(tensors);this.root=root;}
        public Map<String,KAIKokoroTensor> tensors(){return tensors;}
        public Object root(){return root;}
        public KAIKokoroTensor require(String name){KAIKokoroTensor t=tensors.get(name);if(t==null)throw new IllegalArgumentException("Missing Kokoro tensor: "+name);return t;}
        public KAIKokoroTensor get(String name){return tensors.get(name);}
        public int tensorCount(){return tensors.size();}
        public long floatCount(){long n=0;for(KAIKokoroTensor t:tensors.values())n+=t.size();return n;}
    }
    public static Loaded load(Path path) throws IOException {
        KAITorchCheckpoint.Loaded generic=KAITorchCheckpoint.load(path);
        LinkedHashMap<String,KAIKokoroTensor> out=new LinkedHashMap<>();
        for(Map.Entry<String,KAITorchTensor> e:generic.tensors().entrySet()){
            KAITorchTensor t=e.getValue();
            out.put(e.getKey(),new KAIKokoroTensor(e.getKey(),t.shape(),t.data()));
        }
        return new Loaded(out,generic.root());
    }
}
