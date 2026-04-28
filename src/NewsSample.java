package AI;
import java.util.List;

public class NewsSample {
    public String text;
    public int label;

    public List<String> tokens;

    public NewsSample(String text, int label) {
        this.text = text;
        this.label = label;
    }
}