package AI;
import java.util.*;

public class TFIDFVectorizer {

    private Map<String, Integer> vocabIndex = new HashMap<>();
    private double[] idf; // idf per vocab index

    public int vocabSize() {
        return vocabIndex.size();
    }

    public Map<String, Integer> getVocabIndex() {
        return vocabIndex;
    }

    public void fit(List<NewsSample> samples, int maxVocab) {
        Map<String, Integer> df = new HashMap<>();
        int N = samples.size();

        for (NewsSample s : samples) {
            Set<String> unique = new HashSet<>(s.tokens);
            for (String w : unique) {
                df.put(w, df.getOrDefault(w, 0) + 1);
            }
        }

        // sort by document frequency desc
        List<Map.Entry<String, Integer>> list = new ArrayList<>(df.entrySet());
        list.sort((a, b) -> Integer.compare(b.getValue(), a.getValue()));

        int limit = Math.min(maxVocab, list.size());
        vocabIndex.clear();

        for (int i = 0; i < limit; i++) {
            vocabIndex.put(list.get(i).getKey(), i);
        }

        idf = new double[limit];

        for (Map.Entry<String, Integer> e : vocabIndex.entrySet()) {
            String word = e.getKey();
            int idx = e.getValue();
            int dfi = df.getOrDefault(word, 1);

            // smooth IDF
            idf[idx] = Math.log((N + 1.0) / (dfi + 1.0)) + 1.0;
        }
    }

    public double[] transform(NewsSample sample) {
        double[] vec = new double[vocabIndex.size()];
        if (sample.tokens == null || sample.tokens.isEmpty()) return vec;

        Map<Integer, Integer> tf = new HashMap<>();

        for (String w : sample.tokens) {
            Integer idx = vocabIndex.get(w);
            if (idx == null) continue;
            tf.put(idx, tf.getOrDefault(idx, 0) + 1);
        }

        for (Map.Entry<Integer, Integer> e : tf.entrySet()) {
            int idx = e.getKey();
            int count = e.getValue();

            double termFreq = count; // raw TF
            vec[idx] = termFreq * idf[idx];
        }

        // optional normalization (L2)
        double norm = 0;
        for (double v : vec) norm += v * v;
        norm = Math.sqrt(norm);

        if (norm > 0) {
            for (int i = 0; i < vec.length; i++) vec[i] /= norm;
        }

        return vec;
    }

    public double[][] transformAll(List<NewsSample> samples) {
        double[][] X = new double[samples.size()][];
        for (int i = 0; i < samples.size(); i++) {
            X[i] = transform(samples.get(i));
        }
        return X;
    }
}
