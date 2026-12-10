package cl.mc3d.kai.kokoro;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Kokoro JSON configuration. The file name is intentionally unrestricted. */
public final class KAIKokoroConfig {
    public final int nToken;
    public final int hiddenDim;
    public final int styleDim;
    public final int nLayer;
    public final int maxDur;
    public final int textEncoderKernelSize;
    public final int contextLength;
    public final int bertHidden;
    public final int bertEmbedding;
    public final int bertHeads;
    public final int bertIntermediate;
    public final int bertLayers;
    public final double dropout;
    public final Map<String,Integer> vocab;
    public final int[] upsampleRates;
    public final int[] upsampleKernelSizes;
    public final int istftHop;
    public final int istftNfft;
    public final int upsampleInitialChannel;
    public final int[] resblockKernelSizes;
    public final int[][] resblockDilations;

    private KAIKokoroConfig(Map<String,Object> root) {
        nToken = integer(root, "n_token", 178);
        hiddenDim = integer(root, "hidden_dim", 512);
        styleDim = integer(root, "style_dim", 128);
        nLayer = integer(root, "n_layer", 3);
        maxDur = integer(root, "max_dur", 50);
        textEncoderKernelSize = integer(root, "text_encoder_kernel_size", 5);
        dropout = decimal(root, "dropout", 0.2);

        Map<String,Object> plbert = object(root.get("plbert"), "plbert");
        bertHidden = integer(plbert, "hidden_size", 768);
        bertEmbedding = integer(plbert, "embedding_size", 128); // AlbertConfig default
        bertHeads = integer(plbert, "num_attention_heads", 12);
        bertIntermediate = integer(plbert, "intermediate_size", 2048);
        bertLayers = integer(plbert, "num_hidden_layers", 12);
        contextLength = integer(plbert, "max_position_embeddings", 512);

        Map<String,Object> rawVocab = object(root.get("vocab"), "vocab");
        LinkedHashMap<String,Integer> vm = new LinkedHashMap<>();
        for (Map.Entry<String,Object> e : rawVocab.entrySet()) {
            if (e.getValue() instanceof Number n) vm.put(e.getKey(), n.intValue());
        }
        vocab = Map.copyOf(vm);
        if (vocab.isEmpty()) throw new IllegalArgumentException("Kokoro config has empty vocab");

        Map<String,Object> istft = object(root.get("istftnet"), "istftnet");
        upsampleRates = ints(istft.get("upsample_rates"), new int[]{10,6});
        upsampleKernelSizes = ints(istft.get("upsample_kernel_sizes"), new int[]{20,12});
        istftHop = integer(istft, "gen_istft_hop_size", 5);
        istftNfft = integer(istft, "gen_istft_n_fft", 20);
        upsampleInitialChannel = integer(istft, "upsample_initial_channel", 512);
        resblockKernelSizes = ints(istft.get("resblock_kernel_sizes"), new int[]{3,7,11});
        Object d = istft.get("resblock_dilation_sizes");
        if (d instanceof List<?> rows) {
            resblockDilations = new int[rows.size()][];
            for (int i=0;i<rows.size();i++) resblockDilations[i]=ints(rows.get(i),new int[]{1,3,5});
        } else {
            resblockDilations = new int[][]{{1,3,5},{1,3,5},{1,3,5}};
        }
    }

    public static KAIKokoroConfig load(Path path) throws IOException {
        if (path == null || !Files.isRegularFile(path)) throw new IOException("Kokoro config not found: " + path);
        Object parsed = new Json(Files.readString(path, StandardCharsets.UTF_8)).parse();
        if (!(parsed instanceof Map<?,?> m)) throw new IOException("Kokoro config root must be JSON object");
        @SuppressWarnings("unchecked") Map<String,Object> root=(Map<String,Object>)m;
        return new KAIKokoroConfig(root);
    }

    public int[] encodePhonemes(String phonemes) {
        ArrayList<Integer> ids = new ArrayList<>();
        ids.add(0);
        if (phonemes != null) {
            phonemes.codePoints().forEach(cp -> {
                String s = new String(Character.toChars(cp));
                Integer id=vocab.get(s);
                if (id!=null) ids.add(id);
            });
        }
        ids.add(0);
        if (ids.size()>contextLength) throw new IllegalArgumentException("Kokoro token context " + ids.size() + " > " + contextLength);
        int[] out=new int[ids.size()]; for(int i=0;i<out.length;i++)out[i]=ids.get(i); return out;
    }

    private static Map<String,Object> object(Object o,String name){
        if(!(o instanceof Map<?,?> m)) throw new IllegalArgumentException("Missing/invalid Kokoro config object: "+name);
        @SuppressWarnings("unchecked") Map<String,Object> x=(Map<String,Object>)m; return x;
    }
    private static int integer(Map<String,Object> m,String k,int d){Object o=m.get(k);return o instanceof Number n?n.intValue():d;}
    private static double decimal(Map<String,Object> m,String k,double d){Object o=m.get(k);return o instanceof Number n?n.doubleValue():d;}
    private static int[] ints(Object o,int[] d){
        if(!(o instanceof List<?> l)) return d.clone();
        int[] r=new int[l.size()]; for(int i=0;i<r.length;i++) r[i]=((Number)l.get(i)).intValue(); return r;
    }

    /** Tiny dependency-free JSON reader sufficient for model configuration files. */
    private static final class Json {
        private final String s; private int p;
        Json(String s){this.s=s;}
        Object parse(){ Object v=value(); ws(); if(p!=s.length())err("trailing data"); return v; }
        private Object value(){ ws(); if(p>=s.length())err("eof"); char c=s.charAt(p);
            if(c=='{')return obj(); if(c=='[')return arr(); if(c=='\"')return str();
            if(c=='t'){lit("true");return Boolean.TRUE;} if(c=='f'){lit("false");return Boolean.FALSE;} if(c=='n'){lit("null");return null;}
            return num(); }
        private Map<String,Object> obj(){ LinkedHashMap<String,Object> m=new LinkedHashMap<>(); p++; ws(); if(eat('}'))return m;
            while(true){ws();String k=str();ws();need(':');Object v=value();m.put(k,v);ws();if(eat('}'))return m;need(',');}}
        private List<Object> arr(){ArrayList<Object> a=new ArrayList<>();p++;ws();if(eat(']'))return a;while(true){a.add(value());ws();if(eat(']'))return a;need(',');}}
        private String str(){need('\"');StringBuilder b=new StringBuilder();while(p<s.length()){char c=s.charAt(p++);if(c=='\"')return b.toString();if(c=='\\'){if(p>=s.length())err("escape eof");char e=s.charAt(p++);switch(e){case '\"','\\','/'->b.append(e);case'b'->b.append('\b');case'f'->b.append('\f');case'n'->b.append('\n');case'r'->b.append('\r');case't'->b.append('\t');case'u'->{if(p+4>s.length())err("unicode");b.append((char)Integer.parseInt(s.substring(p,p+4),16));p+=4;}default->err("escape");}}else b.append(c);}err("string eof");return null;}
        private Number num(){int st=p;if(p<s.length()&&(s.charAt(p)=='-'||s.charAt(p)=='+'))p++;while(p<s.length()&&Character.isDigit(s.charAt(p)))p++;boolean f=false;if(p<s.length()&&s.charAt(p)=='.'){f=true;p++;while(p<s.length()&&Character.isDigit(s.charAt(p)))p++;}if(p<s.length()&&(s.charAt(p)=='e'||s.charAt(p)=='E')){f=true;p++;if(p<s.length()&&(s.charAt(p)=='+'||s.charAt(p)=='-'))p++;while(p<s.length()&&Character.isDigit(s.charAt(p)))p++;}String n=s.substring(st,p);try{return f?Double.valueOf(n):Long.valueOf(n);}catch(Exception e){err("number "+n);return 0;}}
        private void lit(String x){if(!s.startsWith(x,p))err(x);p+=x.length();}
        private void ws(){while(p<s.length()&&Character.isWhitespace(s.charAt(p)))p++;}
        private boolean eat(char c){if(p<s.length()&&s.charAt(p)==c){p++;return true;}return false;}
        private void need(char c){if(!eat(c))err("expected "+c);}
        private void err(String m){throw new IllegalArgumentException("JSON at "+p+": "+m);}
    }
}
