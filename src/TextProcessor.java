package AI;
import java.util.*;

public class TextProcessor {

    // small stopword list (you can expand it)
    private static final Set<String> STOPWORDS = new HashSet<>(Arrays.asList(
            "the","is","and","a","to","of","in","on","for","with","at","by","an","be",
            "this","that","it","as","are","was","were","from","or","but","not","have",
            "has","had","they","he","she","we","you","i","their","his","her","its"
    ));

    public static List<String> preprocess(String text) {
        text = text.toLowerCase();
        text = text.replaceAll("[^a-z0-9 ]", " ");  // keep letters + numbers
        text = text.replaceAll("\\s+", " ").trim();

        if (text.isEmpty()) return new ArrayList<>();

        String[] parts = text.split(" ");
        List<String> tokens = new ArrayList<>();

        for (String p : parts) {
            if (p.length() < 2) continue;
            if (STOPWORDS.contains(p)) continue;
            tokens.add(p);
        }

        return tokens;
    }
}
